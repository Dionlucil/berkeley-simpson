import os, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from PIL import Image
os.chdir(os.path.dirname(os.path.abspath(__file__)))
NAVY="#111b2e"; BG="#f7f8fc"; INK="#1c2942"; GREY="#5b6b87"; OR="#e2552f"; BL="#2c6fbb"; SL="#7a8aa6"
SRC="Data: UC Berkeley graduate admissions, fall 1973, six largest departments (R: UCBAdmissions)"
def T(f,x,y,s,size,c=INK,w="normal",ha="left"):
    f.text(x/1080,1-y/1080,s,fontsize=size*0.98,color=c,fontweight=w,ha=ha,va="center",linespacing=1.55)
def card(n,title,sub):
    f=plt.figure(figsize=(10.8,10.8),dpi=100,facecolor=BG)
    f.add_artist(Rectangle((0,1-38/1080),1,38/1080,color=NAVY,transform=f.transFigure))
    T(f,65,110,title,29,NAVY,"bold"); T(f,65,200,sub,17.5,GREY)
    T(f,65,1032,SRC,12,GREY); T(f,1015,1032,f"{n}/4",12.5,GREY,ha="right")
    return f
def save(f,name):
    f.savefig("cards/"+name+".png",dpi=100,facecolor=BG); plt.close(f)
    Image.open("cards/"+name+".png").convert("RGB").save("cards/"+name+".jpg",quality=95)
def axes(f,r):
    a=f.add_axes(r,facecolor=BG); a.spines[["top","right"]].set_visible(False); a.tick_params(labelsize=13); return a
d=pd.read_csv("results_by_dept.csv",index_col=0); s=pd.read_csv("results_summary.csv",index_col=0)

f=card(1,"Did Berkeley admit women\nless often than men?","Applications to the six largest graduate departments, 1973: 4,526 people.")
for x,big,small in [(65,"44.5%","of men applying\nwere admitted"),(385,"30.4%","of women applying\nwere admitted"),(735,"1.84","pooled odds ratio,\nmen vs women")]:
    T(f,x,330,big,40,OR,"bold"); T(f,x,415,small,16,INK)
a=axes(f,[0.12,0.2,0.82,0.30]); x=np.arange(6)
a.bar(x-.2,d.men_rate,.4,color=BL,label="men"); a.bar(x+.2,d.women_rate,.4,color=OR,label="women")
a.set_xticks(x,[f"Dept {k}" for k in d.index],fontsize=13); a.set_ylabel("admission rate",fontsize=13); a.legend(frameon=False,fontsize=13)
T(f,65,975,"Inside each department the rates look different. Which view is right?",17.5)
save(f,"card1_question")

f=card(2,"Method and equations","Odds ratios, Mantel-Haenszel pooling and standardisation.")
def H(y,s_): T(f,65,y,s_,19.5,OR,"bold")
H(250,"Odds ratio for one table"); T(f,65,312,r"$\widehat{\mathrm{OR}}=\dfrac{a\,d}{b\,c},\qquad \mathrm{SE}[\log\widehat{\mathrm{OR}}]=\sqrt{1/a+1/b+1/c+1/d}$",23)
H(395,"One common odds ratio over K departments"); T(f,65,485,r"$\widehat{\mathrm{OR}}_{\mathrm{MH}}=\dfrac{\sum_k a_kd_k/n_k}{\sum_k b_kc_k/n_k}$",23)
H(600,"Standardised rate, weights = share of all applicants"); T(f,65,670,r"$\bar p^{\,\mathrm{std}}_g=\sum_k w_k\,\hat p_{gk}$",23)
T(f,65,790,"Also run: Cochran-Mantel-Haenszel test, Breslow-Day (Tarone) test of\nwhether the department odds ratios are equal, drop-one-department\nchecks, and 5,000 bootstrap draws that resample all 4,526 applicants.",17.5,INK)
T(f,65,900,"Data are published counts, so there are no applicant-level covariates.",14.5,GREY)
save(f,"card2_equations")

f=card(3,"Department odds ratios","Men vs women, 95% intervals. Below 1 means women had higher odds.")
a=axes(f,[0.14,0.3,0.8,0.42]); y=np.arange(6)[::-1]
cols=[OR if h<1 else SL for h in d.hi]
a.hlines(y,d.lo,d.hi,color=cols,lw=4); a.scatter(d.OR,y,color=cols,s=90,zorder=3)
a.axvline(1,color=INK,lw=.8); a.axvline(s.loc["Mantel-Haenszel OR","estimate"],color=BL,ls="--",lw=1.3)
a.set_xscale("log"); a.set_xticks([.2,.5,1,2],["0.2","0.5","1","2"]); a.set_yticks(y,[f"Dept {k}" for k in d.index],fontsize=13.5)
a.set_xlabel("odds ratio, men vs women (log scale)",fontsize=13)
a.text(s.loc["Mantel-Haenszel OR","estimate"]*1.03,5.45,"pooled across departments: 0.90",fontsize=12.5,color=BL)
T(f,65,880,"Only department A differs clearly, and it favours women (OR 0.35).\nThe other five are close to 1 with wide intervals.",17.5,NAVY,"bold")
T(f,65,970,"Women's applications went mostly to departments with low admission rates:\ncorrelation between department rate and share of women, r = -0.79 (n = 6).",14.5,GREY)
save(f,"card3_chart")

lo=s.loc["standardised rate gap (men - women)"]
f=card(4,"Results","The 1.84 pooled odds ratio turns into 0.90 once department is held fixed.")
T(f,690,262,"estimate",16,GREY,ha="right"); T(f,1015,262,"95% bootstrap interval",16,GREY,ha="right")
for y_,n_,k,fmt in [(320,"Pooled odds ratio","pooled OR","{:.2f}"),(380,"Mantel-Haenszel odds ratio","Mantel-Haenszel OR","{:.2f}"),(440,"Standardised rate gap (men - women)","standardised rate gap (men - women)","{:+.3f}")]:
    r=s.loc[k]; T(f,65,y_,n_,19); T(f,690,y_,fmt.format(r.estimate),22,NAVY,"bold","right"); T(f,1015,y_,fmt.format(r.ci_low)+" to "+fmt.format(r.ci_high),17,NAVY,"bold","right")
T(f,65,570,"Standardised to the same department mix, women were\nadmitted at 43.0% and men at 38.7%. The interval for the gap\nis -7.6 to -0.4 points.",18.5,OR,"bold")
T(f,65,740,"Limits: one year, six departments, binary sex. Department A drives the\nBreslow-Day test (p = 0.002), so the odds ratio is not common to all\ndepartments. Controlling for department does not show there was no\nbias earlier in the pipeline, only that it is not visible in these counts.",16,GREY)
T(f,65,900,"github.com/Dionlucil/berkeley-simpson",24,NAVY,"bold")
save(f,"card4_results")
