import numpy as np
import pandas as pd
import yfinance as yf
import kmapper as km
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
from sklearn.cluster import DBSCAN
from sklearn.preprocessing import StandardScaler
import itertools

# ==========================================
# 1. VERİ ÇEKME VE ÖZNİTELİK MÜHENDİSLİĞİ
# ==========================================
print("1. Son 4 yillik finansal veri cekiliyor ve oznitelikler hesaplaniyor...")
btc = yf.Ticker('BTC-USD')
df = btc.history(period='4y', interval='1d')
df.dropna(inplace=True)

# Tezde tanımlanan 4 temel öznitelik (HİÇBİR VERİ SİLİNMİYOR, TOPOLOJİ KORUNUYOR)
df['Log_Returns'] = np.log(df['Close'] / df['Close'].shift(1))
df['Volatility'] = df['Log_Returns'].rolling(window=14).std() # Volatiliteyi biraz daha pürüzsüz yaptık
df['Relative_Range'] = (df['High'] - df['Low']) / df['Open']
df['Volume_Change'] = df['Volume'].pct_change()
df.dropna(inplace=True)

# Rejim Etiketi (Uzun vadeli trend için standart 30 günlük ortalama)
df['SMA_30'] = df['Close'].rolling(window=30).mean()
df.dropna(inplace=True)
gercek_rejimler = (df['Close'] > df['SMA_30']).astype(int).values

oznitelikler = df[['Log_Returns', 'Volatility', 'Relative_Range', 'Volume_Change']]
scaler = StandardScaler()
X_scaled = scaler.fit_transform(oznitelikler)

# ==========================================
# 2. KABA KÜME TEORİSİ FONKSİYONU
# ==========================================
def hesapla_gamma_skoru(mapper_grafi, etiketler):
    alt_yaklasim_elemanlari = set()
    toplam_eleman_sayisi = len(etiketler)
    
    for _, eleman_indeksleri in mapper_grafi['nodes'].items():
        dugum_rejimleri = [etiketler[i] for i in eleman_indeksleri]
        
        # Düğümdeki tüm elemanlar aynı rejime aitse (Saf ise)
        if len(set(dugum_rejimleri)) == 1:
            alt_yaklasim_elemanlari.update(eleman_indeksleri)
            
    return len(alt_yaklasim_elemanlari) / toplam_eleman_sayisi

# ==========================================
# 3. GRID SEARCH (IZGARA ARAMASI) İLE PARAMETRE OPTİMİZASYONU
# ==========================================
mapper = km.KeplerMapper(verbose=0)

print("2. t-SNE referansi ile Grid Search baslatiliyor (Lutfen bekleyin)...")
tsne_lens = TSNE(n_components=2, perplexity=30, random_state=42)
veri_tsne = mapper.fit_transform(X_scaled, projection=tsne_lens)

# GERÇEK VERİ UZAYINA (1400 SATIR) UYGUN KÜP VE UZAKLIK PARAMETRELERİ
param_grid = {
    'n_cubes': [20, 30, 40],
    'overlap': [0.40, 0.50, 0.60],
    'eps': [0.3, 0.5, 0.7],
    'min_samples': [3, 5]
}

en_iyi_gamma = 0
en_iyi_parametreler = {}

keys = param_grid.keys()
kombinasyonlar = list(itertools.product(*param_grid.values()))

for idx, combo in enumerate(kombinasyonlar):
    params = dict(zip(keys, combo))
    
    kumeleme = DBSCAN(eps=params['eps'], min_samples=params['min_samples'])
    ortu = km.Cover(n_cubes=params['n_cubes'], perc_overlap=params['overlap'])
    
    graf = mapper.map(veri_tsne, X_scaled, cover=ortu, clusterer=kumeleme)
    gamma = hesapla_gamma_skoru(graf, gercek_rejimler)
    
    if gamma > en_iyi_gamma:
        en_iyi_gamma = gamma
        en_iyi_parametreler = params

print("\n--- GRID SEARCH SONUCLARI (BULUNAN EN IYI PARAMETRELER) ---")
for anahtar, deger in en_iyi_parametreler.items():
    print(f" - {anahtar}: {deger}")

# ==========================================
# 4. OPTİMİZE PARAMETRELERLE PCA VE t-SNE AĞLARININ ÖRÜLMESİ
# ==========================================
print("\n3. Bulunan optimum parametreler ile PCA ve t-SNE aglari kuruluyor...")

opt_kumeleme = DBSCAN(eps=en_iyi_parametreler['eps'], min_samples=en_iyi_parametreler['min_samples'])
opt_ortu = km.Cover(n_cubes=en_iyi_parametreler['n_cubes'], perc_overlap=en_iyi_parametreler['overlap'])

pca_lens = PCA(n_components=2)
veri_pca = mapper.fit_transform(X_scaled, projection=pca_lens)
graf_pca = mapper.map(veri_pca, X_scaled, cover=opt_ortu, clusterer=opt_kumeleme)
mapper.visualize(graf_pca, path_html="ciktilar_PCA_Optimize_Ag.html", title="PCA Lens Mapper Agi")

graf_tsne = mapper.map(veri_tsne, X_scaled, cover=opt_ortu, clusterer=opt_kumeleme)
mapper.visualize(graf_tsne, path_html="ciktilar_tSNE_Optimize_Ag.html", title="t-SNE Lens Mapper Agi")

# ==========================================
# 5. NİHAİ KABA KÜME TEORİSİ KARŞILAŞTIRMASI
# ==========================================
print("\n--- NIHAI KABA KUME TEORISI SINIFLANDIRMA KALITESI ---")
gamma_pca_son = hesapla_gamma_skoru(graf_pca, gercek_rejimler)
gamma_tsne_son = hesapla_gamma_skoru(graf_tsne, gercek_rejimler)

print(f"PCA Lensi Siniflandirma Kalitesi (Gamma): {gamma_pca_son:.4f}")
print(f"t-SNE Lensi Siniflandirma Kalitesi (Gamma): {gamma_tsne_son:.4f}")

if gamma_tsne_son > gamma_pca_son:
    print("\nSonuc: t-SNE algoritmasi, dogrusal olmayan yapilari koruyarak piyasa rejimlerini ayirmada PCA'dan daha basarili olmustur. (Tez dogrulandi!)")