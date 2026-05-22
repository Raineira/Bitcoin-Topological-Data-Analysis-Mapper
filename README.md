# Topolojik Veri Analizi (TDA) ve Mapper Algoritması

Bu proje, yüksek boyutlu ve karmaşık veri setlerinin geometrik yapılarını görselleştirmek için Topolojik Veri Analizi (TDA) temelli **Mapper Algoritması**'nı kullanan akademik bir uygulamadır. Çalışma, doğrusal (PCA) ve doğrusal olmayan (t-SNE) boyut indirgeme yöntemlerinin (lens fonksiyonlarının) topolojik ağlar üzerindeki etkisini karşılaştırmakta ve oluşturulan ağların sınıflandırma kalitesini **Kaba Küme Teorisi (Rough Set Theory)** ile matematiksel olarak doğrulamaktadır.

Örnek uygulama (case study) olarak finansal zaman serileri seçilmiş olup, canlı piyasa verileri üzerinden rejim (trend) analizi gerçekleştirilmektedir.

## Projenin Temel Özellikleri

* **Dinamik Veri Çekimi ve Öznitelik Mühendisliği:** `yfinance` kütüphanesi kullanılarak son 4 yıllık finansal veriler canlı olarak çekilir. Ham fiyatlar yerine analize uygun olarak logaritmik getiri, volatilite, göreceli aralık ve hacim değişimi gibi öznitelikler hesaplanır.
* **Otomatik Parametre Optimizasyonu (Grid Search):** Mapper algoritmasının temel hiperparametreleri (Küp Sayısı, Örtüşme Oranı, DBSCAN $\epsilon$ ve MinSamples değerleri) rastgele değil, Sınıflandırma Kalitesi ($\gamma$) skorunu maksimize edecek şekilde Izgara Araması ile algoritmik olarak seçilir.
* **Lens Fonksiyonlarının Karşılaştırılması:**
  * **PCA (Temel Bileşenler Analizi):** Genel veri yapılarında küresel varyansı korumaya odaklanan doğrusal boyut indirgeme.
  * **t-SNE (t-Dağılımlı Stokastik Komşu Gömme):** Karmaşık verilerdeki yerel komşulukları ve doğrusal olmayan bükülmeleri korumaya odaklanan manifold öğrenme algoritması.
* **Matematiksel Doğrulama:** Algoritmaların veriyi ne kadar saf (homojen) düğümlere ayırabildiği, Kaba Küme Teorisi'ndeki Sınıflandırma Kalitesi ($\gamma$) metriği ile ölçülür.

## 🛠️ Kurulum ve Bağımlılıklar

Projeyi kendi bilgisayarınızda çalıştırmak için Python 3.x yüklü olmalıdır. Gerekli kütüphaneleri aşağıdaki komut ile kurabilirsiniz:

```bash
pip install numpy pandas yfinance kmapper scikit-learn

💻 Kullanım
Projenin ana dizininde terminal veya komut satırını açarak aşağıdaki kodu çalıştırmanız yeterlidir:

```bash

python mapper_analizi.py

Çalışma Akışı:Veriler internet üzerinden çekilir ve Z-Skoru ile standartlaştırılır.
t-SNE haritası üzerinden Grid Search algoritması başlatılır ve en yüksek $\gamma$ skorunu veren optimum topolojik parametreler bulunur.
Bulunan bu optimum parametrelerle hem PCA hem de t-SNE tabanlı iki ayrı Mapper ağı inşa edilir.
Çıktılar proje klasörüne interaktif HTML dosyaları olarak kaydedilir.

📊 Çıktılar
Kod çalışmayı tamamladığında, proje dizininde tarayıcı üzerinden interaktif olarak incelenebilecek iki adet HTML dosyası oluşturulacaktır:

ciktilar_PCA_Optimize_Ag.html

ciktilar_tSNE_Optimize_Ag.html

Bu ağlar üzerinde gezinerek veri noktalarının nasıl kümelendiğini, hangi düğümlerin birbiriyle bağ kurduğunu ve algoritmaların sınır bölgelerini (belirsizlikleri) nasıl izole ettiğini detaylıca inceleyebilirsiniz.

🎓 Akademik Bilgi
Bu proje, lisans bitirme tezi kapsamında geliştirilmiştir. Amaç, karmaşık veri yığınları içindeki saklı örüntüleri geleneksel istatistiksel yöntemler yerine topolojik bir perspektifle modellemek ve analiz sürecindeki belirsizlikleri Kaba Küme Teorisi ile sayısallaştırmaktır.