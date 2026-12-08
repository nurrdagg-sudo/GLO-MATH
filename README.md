# GLO-MATH Web Uygulaması

Eğitim ve araştırma amaçlı Streamlit prototipi.

## İçerik
- 2B reaksiyon-difüzyon temelli tümör mikroçevresi simülasyonu
- MR görüntüsü yükleme ve basit yoğunluk eşikleme
- Temel görüntü özellikleri çıkarımı
- Parametre duyarlılık taraması
- Varsayımsal müdahale senaryoları

## Çalıştırma
Python 3.10 veya üstü önerilir.

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Web'de yayınlama
1. Dosyaları GitHub deposuna yükleyin.
2. Streamlit Community Cloud'da depoyu seçin.
3. Ana dosya olarak `app.py` belirleyin.
4. Deploy işlemini başlatın.

## Bilimsel ve etik sınırlar
Bu prototip klinik tanı veya tedavi aracı değildir. Model katsayıları normalize edilmiş varsayımsal başlangıç değerleridir; makalelerden doğrulanmış biyolojik sabitler olarak sunulmaz. MR modülündeki eşikleme klinik tümör segmentasyonu değildir. Yalnızca kullanım hakkı bulunan ve kişisel kimlik bilgisi içermeyen eğitim/araştırma görüntüleri kullanılmalıdır.
