import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from scipy import ndimage
import pandas as pd

st.set_page_config(page_title='GLO-MATH', page_icon='🧠', layout='wide')
st.title('🧠 GLO-MATH')
st.caption('Glioblastoma mikroçevresi için eğitim ve araştırma amaçlı matematiksel simülasyon prototipi')
st.warning('Klinik tanı koymaz, hastaya özel tahmin yapmaz ve tedavi önermez. Model katsayıları normalize edilmiş varsayımsal değerlerdir; klinik biyolojik sabitler değildir.')

with st.sidebar:
    st.header('Model ayarları')
    n = st.slider('Izgara boyutu', 30, 80, 60, 10)
    steps = st.slider('Simülasyon adımı', 50, 300, 180, 10)
    dt = st.select_slider('Zaman adımı (normalize)', [0.01, 0.015, 0.02], value=0.02)
    st.subheader('Biyofiziksel parametreler')
    rp = st.slider('Çoğalma katsayısı rₚ', 0.01, 0.20, 0.08, 0.01)
    di = st.slider('Göç katsayısı Dᵢ', 0.01, 0.15, 0.07, 0.01)
    qo = st.slider('Oksijen tüketimi qO', 0.0, 0.15, 0.06, 0.01)
    qg = st.slider('Glikoz tüketimi qG', 0.0, 0.15, 0.05, 0.01)
    hshift = st.slider('Hipoksiye bağlı geçiş etkisi', 0.0, 1.0, 0.35, 0.05)
    micro = st.slider('Mikroglia kaynak katsayısı', 0.0, 0.10, 0.03, 0.01)
    st.subheader('Varsayımsal senaryo')
    eta_p = st.slider('Çoğalan popülasyonda varsayımsal azalma', 0.0, 0.15, 0.0, 0.01)
    eta_i = st.slider('Göç eden popülasyonda varsayımsal azalma', 0.0, 0.15, 0.0, 0.01)

def lap(a):
    p = np.pad(a, 1, mode='edge')
    return p[1:-1,:-2] + p[1:-1,2:] + p[:-2,1:-1] + p[2:,1:-1] - 4*p[1:-1,1:-1]

def vascular(n):
    y,x=np.mgrid[0:n,0:n]; v=np.zeros((n,n))
    for cx,cy,sx,sy in [(n*.25,n*.25,n*.12,n*.18),(n*.72,n*.3,n*.15,n*.12),(n*.35,n*.75,n*.18,n*.13),(n*.78,n*.75,n*.12,n*.17)]:
        v += np.exp(-(((x-cx)/sx)**2+((y-cy)/sy)**2)/2)
    return v/(v.max()+1e-9)

def run_model(n, steps, dt, rp, di, qo, qg, hs, micro, ep, ei, seed=None):
    y,x=np.mgrid[0:n,0:n]
    if seed is None:
        seed=(((x-n/2)**2+(y-n/2)**2)<(n/9)**2).astype(float)
    else:
        seed=ndimage.zoom(seed.astype(float),(n/seed.shape[0],n/seed.shape[1]),order=0)[:n,:n]
        if seed.shape!=(n,n):
            tmp=np.zeros((n,n)); tmp[:seed.shape[0],:seed.shape[1]]=seed; seed=tmp
        if seed.max()>0: seed=seed/seed.max()
    Tp=.55*seed; Ti=.12*ndimage.gaussian_filter(seed,2); Tn=np.zeros((n,n))
    O=np.clip(.8-.25*seed,0,1); G=np.clip(.8-.18*seed,0,1); M=.12*seed; C=np.zeros((n,n)); V=vascular(n)
    hist=[]
    for k in range(steps):
        total=np.clip(Tp+Ti+Tn,0,1.5); fO=O/(.25+O+1e-9); fG=G/(.25+G+1e-9)
        H=.35**2/(.35**2+O**2+1e-9); kpi=.006+hs*.025*H; kip=.012*fO
        growth=rp*fO*fG*Tp*(1-total)
        dTp=.035*lap(Tp)+growth-kpi*Tp+kip*Ti-.012*Tp-ep*Tp
        dTi=di*lap(Ti)+kpi*Tp-kip*Ti-.009*Ti-ei*Ti
        death=.012*Tp*(1-fO)+.008*Ti*(1-fO)
        dTn=death-.004*Tn
        dO=.12*lap(O)+.035*V*(1-O)-qo*(Tp+Ti)*fO
        dG=.08*lap(G)+.03*V*(1-G)-qg*(Tp+Ti)*fG
        dM=.04*lap(M)+micro*total/(.15+total)-.015*M
        dC=.04*lap(C)+.025*M-.03*C
        Tp=np.clip(Tp+dt*dTp,0,1); Ti=np.clip(Ti+dt*dTi,0,1); Tn=np.clip(Tn+dt*dTn,0,1)
        O=np.clip(O+dt*dO,0,1); G=np.clip(G+dt*dG,0,1); M=np.clip(M+dt*dM,0,1); C=np.clip(C+dt*dC,0,1)
        if k%max(1,steps//20)==0 or k==steps-1: hist.append([k,float(np.mean(Tp+Ti)),float(np.mean(H)),float(np.mean(Tn))])
    return {'Tp':Tp,'Ti':Ti,'Tn':Tn,'O':O,'G':G,'M':M,'C':C,'V':V,'history':pd.DataFrame(hist,columns=['Adım','Ortalama canlı tümör yoğunluğu','Ortalama hipoksi göstergesi','Ortalama nekrotik bileşen'])}

def plotmap(a,title,cmap='viridis'):
    fig,ax=plt.subplots(figsize=(4,3)); im=ax.imshow(a,cmap=cmap,origin='lower'); ax.set_title(title); ax.axis('off'); fig.colorbar(im,ax=ax,fraction=.046); st.pyplot(fig,clear_figure=True)

t1,t2,t3,t4=st.tabs(['🧮 2B Simülasyon','🩻 MR Görüntü Analizi','📊 AI / Duyarlılık','📘 Bilimsel açıklama'])
with t1:
    st.subheader('Tümör mikroçevresi simülasyonu')
    usemask=st.checkbox('MR sekmesindeki maskeyi başlangıç geometrisi olarak kullan')
    seed=st.session_state.get('mri_mask') if usemask else None
    if usemask and seed is None: st.info('Önce MR sekmesinde görüntü yükleyip maske oluştur.')
    if st.button('Simülasyonu çalıştır',type='primary'):
        with st.spinner('Model hesaplanıyor...'):
            st.session_state['result']=run_model(n,steps,dt,rp,di,qo,qg,hshift,micro,eta_p,eta_i,seed)
    r=st.session_state.get('result')
    if r:
        a,b,c=st.columns(3); a.metric('Canlı tümör yoğunluğu',f'{np.mean(r["Tp"]+r["Ti"]):.3f}'); b.metric('Hipoksi göstergesi',f'{np.mean(.35**2/(.35**2+r["O"]**2+1e-9)):.3f}'); c.metric('Nekrotik bileşen',f'{np.mean(r["Tn"]):.3f}')
        cols=st.columns(3)
        for col,key,title,cm in [(cols[0],'Tp','Çoğalan hücreler','magma'),(cols[1],'Ti','Göç eden hücreler','magma'),(cols[2],'O','Oksijen','viridis'),(cols[0],'G','Glikoz','viridis'),(cols[1],'M','Mikroglia göstergesi','cividis'),(cols[2],'Tn','Nekrotik bileşen','inferno')]:
            with col: plotmap(r[key],title,cm)
        st.line_chart(r['history'].set_index('Adım'))
        st.download_button('Simülasyon özeti CSV',r['history'].to_csv(index=False).encode('utf-8'),'glo_math_simulasyon.csv','text/csv')
    else: st.info('Soldaki parametreleri belirleyip simülasyonu başlat.')

with t2:
    st.subheader('MR görüntüsü: temel segmentasyon ve özellik çıkarımı')
    st.caption('Yoğunluk eşikleme gösterimidir; klinik segmentasyon veya tanı modeli değildir.')
    file=st.file_uploader('Kimlik bilgisi içermeyen araştırma/eğitim görüntüsü yükle',type=['png','jpg','jpeg'])
    if file:
        im=Image.open(file).convert('L'); arr=np.asarray(im,dtype=np.float32); c1,c2=st.columns(2)
        with c1: st.image(im,caption='Giriş görüntüsü',use_container_width=True)
        thr=st.slider('Piksel yoğunluk eşiği',0,255,int(np.percentile(arr,75)))
        mask=arr>=thr; labels,count=ndimage.label(mask)
        if count:
            sizes=np.bincount(labels.ravel()); sizes[0]=0; mask=labels==sizes.argmax()
        mask=ndimage.binary_fill_holes(mask)
        with c2:
            fig,ax=plt.subplots(); ax.imshow(arr,cmap='gray'); ax.contour(mask,levels=[.5],colors='red'); ax.set_title('Eşikleme maskesi'); ax.axis('off'); st.pyplot(fig)
        area=int(mask.sum()); vals=arr[mask] if area else arr.ravel(); per=float(np.sum(mask ^ ndimage.binary_erosion(mask))); circ=float(4*np.pi*area/(per**2+1e-9)) if per else 0
        h,_=np.histogram(vals,bins=32,range=(0,255),density=True); ent=float(-np.sum(h[h>0]*np.log2(h[h>0])))
        features=pd.DataFrame({'Özellik':['Maske alanı (piksel)','Görüntü alanına oran','Ortalama yoğunluk','Yoğunluk standart sapması','Sınır çevresi yaklaşımı','Dairesellik yaklaşımı','Yoğunluk entropisi'],'Değer':[area,float(mask.mean()),float(vals.mean()),float(vals.std()),per,circ,ent]})
        st.dataframe(features,use_container_width=True,hide_index=True); st.session_state['mri_mask']=mask
        st.download_button('MR özellikleri CSV',features.to_csv(index=False).encode('utf-8'),'glo_math_mr_ozellikleri.csv','text/csv')
        st.info('Parlak her alan tümör değildir. Sekans, cihaz, görüntü kalitesi ve uzman etiketleri olmadan biyolojik anlam çıkarılamaz.')
    else: st.info('PNG veya JPG biçiminde araştırma görüntüsü yükleyebilirsin.')

with t3:
    st.subheader('Parametre duyarlılığı ve AI başlangıç analizi')
    st.write('Bu tarama modelin kendi varsayımları altındaki davranışını inceler. Sentetik simülasyon örnekleri klinik veri değildir.')
    ns=st.slider('Senaryo sayısı',8,32,12,4)
    if st.button('Duyarlılık taramasını çalıştır'):
        rng=np.random.default_rng(42); rows=[]; prog=st.progress(0)
        for i in range(ns):
            vals=[float(rng.uniform(max(.005,v*.5),min(upper,max(.01,v*1.5)))) for v,upper in [(rp,.2),(di,.15),(qo,.15),(qg,.15)]]
            out=run_model(min(n,40),min(steps,100),dt,vals[0],vals[1],vals[2],vals[3],hshift,micro,eta_p,eta_i)
            rows.append({'r_p':vals[0],'D_i':vals[1],'q_O':vals[2],'q_G':vals[3],'ortalama_tumor':float(np.mean(out['Tp']+out['Ti'])),'ortalama_hipoksi':float(np.mean(.35**2/(.35**2+out['O']**2+1e-9))),'yayilim_alani':float(np.mean((out['Tp']+out['Ti'])>.08))}); prog.progress((i+1)/ns)
        st.session_state['sens']=pd.DataFrame(rows)
    df=st.session_state.get('sens')
    if df is not None:
        st.dataframe(df,use_container_width=True); corr=df.corr(numeric_only=True).loc[['r_p','D_i','q_O','q_G'],['ortalama_tumor','ortalama_hipoksi','yayilim_alani']]
        fig,ax=plt.subplots(figsize=(7,3)); im=ax.imshow(corr.values,cmap='coolwarm',vmin=-1,vmax=1,aspect='auto'); ax.set_xticks(range(3),corr.columns,rotation=15,ha='right'); ax.set_yticks(range(4),corr.index)
        for i in range(4):
            for j in range(3): ax.text(j,i,f'{corr.iloc[i,j]:.2f}',ha='center',va='center')
        fig.colorbar(im,ax=ax); st.pyplot(fig); st.download_button('Duyarlılık verisi CSV',df.to_csv(index=False).encode('utf-8'),'glo_math_duyarlilik.csv','text/csv')
        st.caption('Korelasyon nedensellik değildir. Random Forest gibi modeller sonraki geliştirme aşamasında, daha geniş ve tasarlanmış simülasyon veri kümesiyle eklenebilir.')

with t4:
    st.subheader('Model varsayımları ve bilimsel sınırlar')
    st.markdown('''
- Reaksiyon-difüzyon yaklaşımıyla hücre ve kaynak dağılımı temsil edilir.
- Çoğalan ve göç eden hücreler ayrı değişkenlerdir.
- Oksijen ve glikoz, sabit ve yapay bir damar-kaynak haritasıyla beslenir.
- Hipoksi, oksijen alanından türetilen normalize bir göstergedir.
- Müdahale katsayıları yalnızca varsayımsal matematiksel senaryolardır.

**Sınırlamalar:** Katsayılar bu prototipte varsayımsaldır; makalelerden doğrulanmış klinik değerler değildir. Mikroglia/TGF-β etkileşimi basitleştirilmiştir. MR eşikleme gerçek tümör segmentasyonu değildir. Uygulama hasta özelinde sonuç, tanı veya tedavi etkinliği üretmez. Agar-boya deneyi yalnızca fiziksel difüzyon yöntemini sınar.

**Bilimsel geliştirme:** Her parametre için makale, DOI, birim, deney koşulu, değer türü ve belirsizlik aralığı içeren kaynak tablosu oluşturulmalıdır. Ölçek dönüşümü yapılmadan fiziksel katsayılar normalize denklemlere aktarılmamalıdır.
''')

st.divider(); st.caption('GLO-MATH | Eğitim ve araştırma prototipi | Klinik kullanım için tasarlanmamıştır')
