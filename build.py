import nbformat as nbf, os
os.chdir(os.path.dirname(os.path.abspath(__file__)))
nb=nbf.v4.new_notebook(); C=[]
md=lambda s:C.append(nbf.v4.new_markdown_cell(s.strip()))
code=lambda s:C.append(nbf.v4.new_code_cell(s.strip()))
md(r"""
# Does the Berkeley admissions data show bias against women? Simpson's paradox, tested

Data: applications to the six largest graduate departments at UC Berkeley in autumn 1973, by department, sex and outcome (Bickel, Hammel and O'Connell, *Science* 1975). The counts ship with R as `UCBAdmissions`; this notebook downloads the table from the Rdatasets mirror (vincentarelbundock.github.io/Rdatasets).

Pooled over departments, men were admitted more often than women. Within most departments the gap points the other way or vanishes. This notebook measures both views, tests whether a single common odds ratio is reasonable, and checks how stable the answer is under resampling.
""")
code(r"""
import os, numpy as np, pandas as pd, matplotlib.pyplot as plt
from scipy import stats
pd.set_option("display.width", 140)
os.makedirs("data", exist_ok=True); os.makedirs("figures", exist_ok=True)
if not os.path.exists("data/ucb.csv"):
    import urllib.request
    urllib.request.urlretrieve("https://vincentarelbundock.github.io/Rdatasets/csv/datasets/UCBAdmissions.csv", "data/ucb.csv")
raw = pd.read_csv("data/ucb.csv")
t = raw.pivot_table(index=["Dept","Gender"], columns="Admit", values="Freq", aggfunc="sum").reset_index()
t.columns.name = None
t["n"] = t.Admitted + t.Rejected; t["rate"] = t.Admitted / t.n
print("applicants:", int(t.n.sum()), "| cells:", len(t))
print(t.round(3).to_string(index=False))
""")
md(r"""
## Step 1: the pooled comparison

For one 2x2 table with admitted/rejected counts $a,b$ for men and $c,d$ for women, the odds ratio is

$$\widehat{\mathrm{OR}}=\frac{a/b}{c/d}=\frac{ad}{bc},\qquad \widehat{\mathrm{SE}}[\log\widehat{\mathrm{OR}}]=\sqrt{\tfrac1a+\tfrac1b+\tfrac1c+\tfrac1d}.$$

An odds ratio above 1 means men had higher odds of admission.
""")
code(r"""
def or_ci(a,b,c,d):
    lo = np.log(a*d/(b*c)); se = np.sqrt(1/a+1/b+1/c+1/d)
    return np.exp(lo), np.exp(lo-1.96*se), np.exp(lo+1.96*se)
M = t[t.Gender=="Male"].set_index("Dept"); F = t[t.Gender=="Female"].set_index("Dept")
pool = [M.Admitted.sum(), M.Rejected.sum(), F.Admitted.sum(), F.Rejected.sum()]
print("pooled admission rate: men %.3f, women %.3f" % (pool[0]/(pool[0]+pool[1]), pool[2]/(pool[2]+pool[3])))
print("pooled OR (men vs women): %.2f  (95%% CI %.2f to %.2f)" % or_ci(*pool))
chi2, p, _, _ = stats.chi2_contingency(np.array([[pool[0],pool[1]],[pool[2],pool[3]]]), correction=False)
print("Pearson chi-square %.1f, p = %.2g" % (chi2, p))
""")
md(r"""
## Step 2: department by department

The same odds ratio computed inside each department. Departments also differ in how many people they admit and in which sex applies to them, which is what produces the reversal.
""")
code(r"""
rows=[]
for d in M.index:
    a,b,c,dd = M.loc[d,"Admitted"], M.loc[d,"Rejected"], F.loc[d,"Admitted"], F.loc[d,"Rejected"]
    o,lo,hi = or_ci(a,b,c,dd)
    rows.append(dict(Dept=d, men_rate=M.loc[d,"rate"], women_rate=F.loc[d,"rate"], OR=o, lo=lo, hi=hi,
                     overall_rate=(a+c)/(a+b+c+dd), share_women=F.loc[d,"n"]/(M.loc[d,"n"]+F.loc[d,"n"]), n=a+b+c+dd))
dept = pd.DataFrame(rows).set_index("Dept")
print(dept.round(3).to_string())
dept.to_csv("results_by_dept.csv")
print("\ncorrelation of department admit rate with share of applicants who are women: r = %.2f" % np.corrcoef(dept.overall_rate, dept.share_women)[0,1])
""")
md(r"""
## Step 3: one common odds ratio across departments

With $K$ strata (departments), the Mantel-Haenszel estimator pools the stratum odds ratios,

$$\widehat{\mathrm{OR}}_{\mathrm{MH}}=\frac{\sum_k a_kd_k/n_k}{\sum_k b_kc_k/n_k},$$

with the Robins-Breslow-Greenland variance for $\log\widehat{\mathrm{OR}}_{\mathrm{MH}}$. The Cochran-Mantel-Haenszel test of $H_0:\mathrm{OR}=1$ in every stratum uses

$$\chi^2_{\mathrm{CMH}}=\frac{\left(\left|\sum_k (a_k-E[a_k])\right|-\tfrac12\right)^2}{\sum_k \mathrm{Var}(a_k)},\quad E[a_k]=\frac{(a_k+b_k)(a_k+c_k)}{n_k}.$$

The Breslow-Day statistic checks whether the stratum odds ratios are homogeneous, comparing each observed $a_k$ with the value implied by $\widehat{\mathrm{OR}}_{\mathrm{MH}}$.
""")
code(r"""
A=M.Admitted.values.astype(float); B=M.Rejected.values.astype(float); Cc=F.Admitted.values.astype(float); D=F.Rejected.values.astype(float)
N=A+B+Cc+D
R=A*D/N; S=B*Cc/N; Pk=(A+D)/N; Q=(B+Cc)/N
or_mh = R.sum()/S.sum()
var_log = (Pk*R).sum()/(2*R.sum()**2) + ((Pk*S+Q*R).sum())/(2*R.sum()*S.sum()) + (Q*S).sum()/(2*S.sum()**2)
lo_mh, hi_mh = np.exp(np.log(or_mh)+np.array([-1,1])*1.96*np.sqrt(var_log))
print("Mantel-Haenszel common OR (men vs women): %.3f  (95%% CI %.3f to %.3f)" % (or_mh, lo_mh, hi_mh))
Ea=(A+B)*(A+Cc)/N; Va=(A+B)*(Cc+D)*(A+Cc)*(B+D)/(N**2*(N-1))
cmh=(abs((A-Ea).sum())-0.5)**2/Va.sum(); print("CMH chi-square %.2f, p = %.3f" % (cmh, stats.chi2.sf(cmh,1)))
# Breslow-Day (with Tarone correction)
def exp_a(k, psi):
    n1=A[k]+B[k]; m1=A[k]+Cc[k]; n0=Cc[k]+D[k]
    roots=np.roots([1-psi, n0-m1+psi*(n1+m1), -psi*n1*m1])
    lo_,hi_=max(0,m1-n0),min(n1,m1)
    return [r.real for r in roots if abs(r.imag)<1e-9 and lo_-1e-9<=r.real<=hi_+1e-9][0]
Ex=np.array([exp_a(k,or_mh) for k in range(len(A))])
Vx=1/(1/Ex+1/(A+B-Ex)+1/(A+Cc-Ex)+1/(Cc+D-(A+Cc)+Ex))
bd=((A-Ex)**2/Vx).sum(); tar=bd-((A-Ex).sum())**2/Vx.sum()
print("Breslow-Day (Tarone) chi-square %.2f on %d df, p = %.4f" % (tar, len(A)-1, stats.chi2.sf(tar,len(A)-1)))
print("departments by contribution:", dict(zip(M.index, ((A-Ex)**2/Vx).round(1))))
""")
md(r"""
## Step 4: standardised admission rates

Direct standardisation answers a different question from the pooled rate: what would each sex's admission rate be if both applied to departments in the same proportions? With weights $w_k=n_k/\sum_j n_j$ (all applicants),

$$\bar p^{\,\mathrm{std}}_g=\sum_k w_k\,\hat p_{gk},\qquad \hat p_{gk}=\frac{\text{admitted}_{gk}}{n_{gk}}.$$
""")
code(r"""
w = (M.n + F.n)/ (M.n.sum()+F.n.sum())
std_m = (w*M.rate).sum(); std_f = (w*F.rate).sum()
raw_m = M.Admitted.sum()/M.n.sum(); raw_f = F.Admitted.sum()/F.n.sum()
print("crude rate:        men %.3f, women %.3f, gap %.3f" % (raw_m, raw_f, raw_m-raw_f))
print("standardised rate: men %.3f, women %.3f, gap %.3f" % (std_m, std_f, std_m-std_f))
""")
md(r"""
## Step 5: how stable is this?

A nonparametric bootstrap treats the 4,526 applicants as an i.i.d. sample. Resampling applicants is a multinomial draw over the 24 (department, sex, outcome) cells with probabilities equal to the observed cell shares. For each of 5,000 draws I recompute the pooled log odds ratio, the Mantel-Haenszel log odds ratio and the standardised rate gap. I also drop each department in turn.
""")
code(r"""
rng=np.random.default_rng(2026)
cells=np.column_stack([A,B,Cc,D]).ravel(); Ntot=int(cells.sum()); pr=cells/Ntot
draws=rng.multinomial(Ntot, pr, size=5000).reshape(5000,-1,4).astype(float)
def stats_from(x):
    a,b,c,d=x[...,0]+.5,x[...,1]+.5,x[...,2]+.5,x[...,3]+.5
    n=a+b+c+d
    pooled=np.log((a.sum(-1)*d.sum(-1))/(b.sum(-1)*c.sum(-1)))
    mh=np.log(((a*d/n).sum(-1))/((b*c/n).sum(-1)))
    nm=a+b; nf=c+d; wk=(nm+nf)/(nm+nf).sum(-1,keepdims=True)
    gap=(wk*(a/nm - c/nf)).sum(-1)
    return pooled,mh,gap
bp,bm,bg=stats_from(draws)
def ci(v): return np.percentile(v,[2.5,97.5])
print("pooled OR      95%% bootstrap interval: %.2f to %.2f" % tuple(np.exp(ci(bp))))
print("MH common OR   95%% bootstrap interval: %.2f to %.2f" % tuple(np.exp(ci(bm))))
print("standardised gap (men - women) interval: %.3f to %.3f" % tuple(ci(bg)))
print("share of draws with pooled OR > 1: %.3f ; with MH OR > 1: %.3f" % ((bp>0).mean(), (bm>0).mean()))
loo=[]
for k in range(len(A)):
    m=np.ones(len(A),bool); m[k]=False
    loo.append(dict(dropped=M.index[k], mh_or=(R[m].sum()/S[m].sum()), pooled_or=(A[m].sum()*D[m].sum())/(B[m].sum()*Cc[m].sum())))
loo=pd.DataFrame(loo).set_index("dropped"); print(loo.round(3))
""")
code(r"""
summary = pd.DataFrame({
 "estimate":[np.exp(np.log(pool[0]*pool[3]/(pool[1]*pool[2]))), or_mh, std_m-std_f],
 "ci_low":[np.exp(ci(bp))[0], np.exp(ci(bm))[0], ci(bg)[0]],
 "ci_high":[np.exp(ci(bp))[1], np.exp(ci(bm))[1], ci(bg)[1]]}, index=["pooled OR","Mantel-Haenszel OR","standardised rate gap (men - women)"])
summary.round(4).to_csv("results_summary.csv"); loo.round(4).to_csv("results_leave_one_out.csv"); print(summary.round(3))
""")
md(r"""
## Figures
""")
code(r"""
NAVY="#111b2e"; OR_="#e2552f"; BL="#2c6fbb"
fig,ax=plt.subplots(1,2,figsize=(12,4.6))
x=np.arange(6); ax[0].bar(x-.2,dept.men_rate,.4,color=BL,label="men"); ax[0].bar(x+.2,dept.women_rate,.4,color=OR_,label="women")
ax[0].set_xticks(x,dept.index); ax[0].set_ylabel("admission rate"); ax[0].set_xlabel("department"); ax[0].legend(frameon=False); ax[0].set_title("Admission rate within each department")
ax[1].scatter(dept.share_women,dept.overall_rate,s=dept.n/4,color=NAVY,alpha=.8)
for k,r in dept.iterrows(): ax[1].annotate(k,(r.share_women,r.overall_rate),xytext=(6,6),textcoords="offset points")
ax[1].set_xlabel("share of applicants who are women"); ax[1].set_ylabel("department admission rate"); ax[1].set_title("Departments women chose admit fewer people")
for a_ in ax: a_.spines[["top","right"]].set_visible(False)
plt.tight_layout(); plt.savefig("figures/dept_rates.png",dpi=140); plt.show()
""")
code(r"""
fig,ax=plt.subplots(figsize=(7,4.2)); y=np.arange(6)[::-1]
ax.hlines(y,dept.lo,dept.hi,color=NAVY,lw=3); ax.scatter(dept.OR,y,color=NAVY,zorder=3); ax.axvline(1,color=OR_,ls="--"); ax.axvline(or_mh,color=BL,lw=1.2)
ax.set_yticks(y,dept.index); ax.set_xscale("log"); ax.set_xlabel("odds ratio, men vs women (log scale)"); ax.set_title("Department odds ratios, blue line = Mantel-Haenszel")
ax.spines[["top","right"]].set_visible(False); plt.tight_layout(); plt.savefig("figures/dept_or.png",dpi=140); plt.show()
""")
md(r"""
## Reading the results

The numbers above are the whole story, so only caveats are added here. The data cover six departments in one year, 4,526 applicants, and sex is recorded as a binary variable. Department choice is itself shaped by things the data do not show, so adjusting for it removes one path to a gap but does not prove or disprove discrimination anywhere upstream (who decides to apply, what prior training they could get, how departments recruit). The department-level odds ratios are also based on small counts in some cells, such as 25 women applicants to department B.
""")
nb.cells=C
nbf.write(nb,"berkeley_simpson.ipynb")
