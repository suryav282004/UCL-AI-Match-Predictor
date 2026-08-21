import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, log_loss

st.set_page_config(page_title="UCL AI Match Predictor", page_icon="🏆", layout="wide")
st.title("🏆 UCL AI Match Predictor")
st.subheader("UEFA Champions League Match Outcome Prediction")
st.info("Educational sports analytics project. Predictions use a synthetic demonstration dataset and user-provided statistics; they are not official forecasts.")

CLUBS = ["Arsenal","Aston Villa","Atletico Madrid","Barcelona","Bayern Munich","Benfica","Borussia Dortmund","Chelsea","Club Brugge","Galatasaray","Inter Milan","Juventus","Liverpool","Manchester City","Manchester United","Marseille","Milan","Monaco","Napoli","Newcastle United","Olympiacos","Paris Saint-Germain","Real Madrid","RB Leipzig","Sporting CP","Tottenham Hotspur"]
STRENGTH = {"Arsenal":88,"Aston Villa":80,"Atletico Madrid":86,"Barcelona":91,"Bayern Munich":91,"Benfica":82,"Borussia Dortmund":84,"Chelsea":85,"Club Brugge":76,"Galatasaray":78,"Inter Milan":90,"Juventus":84,"Liverpool":90,"Manchester City":92,"Manchester United":82,"Marseille":77,"Milan":83,"Monaco":79,"Napoli":85,"Newcastle United":83,"Olympiacos":75,"Paris Saint-Germain":91,"Real Madrid":93,"RB Leipzig":81,"Sporting CP":80,"Tottenham Hotspur":82}
CID = {c:i for i,c in enumerate(CLUBS)}
FEATURES = ["HomeID","AwayID","HomeStrength","AwayStrength","HomeForm","AwayForm","HomeGF","AwayGF","HomeGA","AwayGA","HomeShots","AwayShots","HomePoss","AwayPoss","HomeRest","AwayRest"]

@st.cache_data
def data(n=15000, seed=42):
    r=np.random.default_rng(seed); rows=[]
    for _ in range(n):
        h,a=r.choice(CLUBS,2,replace=False); hs,as_=STRENGTH[h],STRENGTH[a]
        hf=np.clip(r.normal(hs,12),20,100); af=np.clip(r.normal(as_,12),20,100)
        hgf=np.clip(r.normal(1.8+(hs-75)/35,.45),.2,4.5); agf=np.clip(r.normal(1.6+(as_-75)/35,.45),.2,4.5)
        hga=np.clip(r.normal(1.5-(hs-70)/45,.35),.2,3.5); aga=np.clip(r.normal(1.5-(as_-70)/45,.35),.2,3.5)
        hsh=np.clip(r.normal(4.8+(hs-75)/10,1.2),1,12); ash=np.clip(r.normal(4.5+(as_-75)/10,1.2),1,12)
        hp=np.clip(r.normal(50+(hs-as_)*.15+2,6),30,70); ap=np.clip(100-hp+r.normal(0,2),30,70)
        hr,ar=r.integers(3,9),r.integers(3,9)
        score=(hs-as_)*.11+(hf-af)*.06+(hgf-agf)*1.8-(hga-aga)*1.2+(hsh-ash)*.7+(hp-ap)*.08+(hr-ar)*.15+3+r.normal(0,6.5)
        y=2 if score>4 else (0 if score<-4 else 1)
        rows.append([CID[h],CID[a],hs,as_,hf,af,hgf,agf,hga,aga,hsh,ash,hp,ap,hr,ar,y])
    return pd.DataFrame(rows,columns=FEATURES+["Result"])

@st.cache_resource
def train():
    df=data(); X=df[FEATURES]; y=df.Result
    Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.2,random_state=42,stratify=y)
    rf=RandomForestClassifier(n_estimators=250,max_depth=14,min_samples_split=4,min_samples_leaf=2,class_weight="balanced",random_state=42,n_jobs=-1)
    gb=HistGradientBoostingClassifier(learning_rate=.08,max_iter=200,max_leaf_nodes=31,l2_regularization=.2,random_state=42)
    lr=Pipeline([("scale",StandardScaler()),("model",LogisticRegression(max_iter=1000,class_weight="balanced"))])
    ens=VotingClassifier([("rf",rf),("gb",gb),("lr",lr)],voting="soft",weights=[4,4,2])
    models={"Random Forest":rf,"Gradient Boosting":gb,"Logistic Regression":lr,"🏆 Ensemble (Recommended)":ens}
    scores={}
    for name,m in models.items():
        m.fit(Xtr,ytr); p=m.predict(Xte); pr=m.predict_proba(Xte)
        scores[name]=(accuracy_score(yte,p),f1_score(yte,p,average="weighted"),log_loss(yte,pr,labels=[0,1,2]))
    return models,scores,rf,df

models,scores,rf_importance,df=train()

st.sidebar.header("⚽ UCL Match Setup")
home=st.sidebar.selectbox("🏠 Home Team",CLUBS,index=CLUBS.index("Real Madrid"))
away_list=[x for x in CLUBS if x!=home]
away=st.sidebar.selectbox("✈️ Away Team",away_list,index=away_list.index("Bayern Munich") if "Bayern Munich" in away_list else 0)
model_name=st.sidebar.selectbox("🤖 Prediction Model",list(models.keys()),index=3)
st.sidebar.divider()
hf=st.sidebar.slider("Home Form Rating",0,100,82); af=st.sidebar.slider("Away Form Rating",0,100,78)
hgf=st.sidebar.slider("Home Goals Scored / Match",0.0,5.0,2.1,.1); agf=st.sidebar.slider("Away Goals Scored / Match",0.0,5.0,1.9,.1)
hga=st.sidebar.slider("Home Goals Conceded / Match",0.0,4.0,.9,.1); aga=st.sidebar.slider("Away Goals Conceded / Match",0.0,4.0,1.0,.1)
hsh=st.sidebar.slider("Home Shots on Target / Match",0.0,12.0,6.0,.1); ash=st.sidebar.slider("Away Shots on Target / Match",0.0,12.0,5.5,.1)
hp=st.sidebar.slider("Home Possession %",30,70,55); ap=st.sidebar.slider("Away Possession %",30,70,50)
hr=st.sidebar.slider("Home Rest Days",3,10,6); ar=st.sidebar.slider("Away Rest Days",3,10,6)
predict=st.sidebar.button("🏆 Predict UCL Match",use_container_width=True)

st.subheader("🤖 Model Performance Comparison")
table=pd.DataFrame([{"Model":n,"Accuracy":f"{v[0]*100:.2f}%","Weighted F1":f"{v[1]:.3f}","Log Loss ↓":f"{v[2]:.3f}"} for n,v in scores.items()])
st.dataframe(table,use_container_width=True,hide_index=True)

if predict:
    X=pd.DataFrame([[CID[home],CID[away],STRENGTH[home],STRENGTH[away],hf,af,hgf,agf,hga,aga,hsh,ash,hp,ap,hr,ar]],columns=FEATURES)
    model=models[model_name]; prob=model.predict_proba(X)[0]; pred=int(np.argmax(prob)); labels={0:"Away Win",1:"Draw",2:"Home Win"}
    st.divider(); st.header(f"🏟️ {home} vs {away}")
    c1,c2,c3=st.columns(3)
    c1.metric("🏠 Home Win",f"{prob[2]*100:.1f}%"); c2.metric("🤝 Draw",f"{prob[1]*100:.1f}%"); c3.metric("✈️ Away Win",f"{prob[0]*100:.1f}%")
    st.success(f"### 🔮 AI Prediction: {labels[pred]} | Confidence: {prob[pred]*100:.1f}%")
    chart=pd.DataFrame({"Outcome":["Home Win","Draw","Away Win"],"Probability":[prob[2]*100,prob[1]*100,prob[0]*100]})
    st.subheader("📈 Outcome Probability"); st.bar_chart(chart.set_index("Outcome"))
    st.subheader("🧠 AI Match Analysis")
    if STRENGTH[home]-STRENGTH[away]>6: st.info(f"{home} has the stronger baseline club rating.")
    elif STRENGTH[away]-STRENGTH[home]>6: st.info(f"{away} has the stronger baseline club rating.")
    else: st.info("The clubs are closely matched on baseline strength.")
    if hf-af>10: st.info(f"Recent form strongly favours {home}.")
    elif af-hf>10: st.info(f"Recent form strongly favours {away}.")
    else: st.info("Recent form is relatively balanced.")

st.divider(); st.subheader("📊 Feature Importance")
imp=pd.DataFrame({"Feature":FEATURES,"Importance":rf_importance.feature_importances_}).sort_values("Importance",ascending=False)
st.bar_chart(imp.set_index("Feature"))

with st.expander("📋 View Sample Training Data"):
    st.dataframe(df.head(30),use_container_width=True)

st.divider(); st.subheader("ℹ️ About the Project")
st.write("UCL AI Match Predictor compares Random Forest, Gradient Boosting and Logistic Regression, with a soft-voting ensemble as the recommended model. It predicts Home Win, Draw or Away Win using team strength, recent form, attacking and defensive statistics, shots on target, possession and rest days.")
st.caption("Built with Python • Streamlit • Pandas • NumPy • Scikit-learn • Ensemble Machine Learning")
