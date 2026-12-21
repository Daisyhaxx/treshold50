# Threshold50

*Veriden Karara: Gelir Sınıflandırması, Eşik Optimizasyonu ve Adalet Analizi*

*KOÜ Yazılım Kulübü AI Takımı · Proje 2 (Machine Learning)*

---

## 1. Problem
* **Tahmin Hedefi:** Bir bireyin demografik, eğitim, çalışma ve sermaye beyanlarına dayanarak yıllık gelirinin **50.000$** eşiğini aşıp aşmadığını tahmin etmek (`income`).
* **Pozitif Sınıf (`1`):** `>50K` *(Azınlık sınıfı — %23.94)* | **Negatif Sınıf (`0`):** `<=50K` *(Çoğunluk sınıfı — %76.06)*.
* **Tahmin Anı:** Bireyin başvuru/anket formunda mevcut eğitim, çalışma şekli, haftalık çalışma süresi ve yıllık sermaye kazancı/kaybı bilgilerini beyan ettiği; resmi gelir vergisi doğrulamasının henüz tamamlanmadığı aşama.
* **Kavramsal Kullanım Senaryosu (Metodolojik Çerçeve):**
  * *Dengeli Senaryo (Finansal Ürün / Pazarlama Segmentasyonu Örneği):* Yanlış alarm (FP) ve kaçırılan aday (FN) maliyetini dengelemek için **F1-Score** maksimize edilir.
  * *Ön Tarama Senaryosu (Yüksek Recall Örneği):* Gerçek `>50K` adayları kaçırmamak öncelikli olduğunda **Recall** ve **F2-Score** (`scale_pos_weight` / düşük karar eşiği ile) odak noktasına alınır.
* **Uygulanabilirlik Uyarısı:** Yukarıdaki finansal/segmentasyon senaryosu yalnızca hata maliyetlerini (FP vs FN) tartışmak için kurgulanmış **kavramsal bir örnektir**. Veri seti **1994 yılına ve yalnızca ABD'ye** ait olduğundan bu çalışma **gerçek bir kredi veya finansal başvuru sürecine doğrudan uygulanamaz**; farklı dönemlerde, farklı ülkelerde ve farklı demografik alt gruplarda ayrıca yeniden değerlendirme ve doğrulama gerektirir.

---

## 2. Veri
* **Kaynak:** [UCI Machine Learning Repository — Adult Dataset](https://archive.ics.uci.edu/dataset/2/adult) *(Kohavi & Becker, 1996)*.
* **Lisans:** Creative Commons Attribution 4.0 International (**CC BY 4.0**).
* **Boyut:** Ham veri `48.842` kayıt ve `15` sütundan oluşur (`data/adult.csv`). Tüm 15 sütunu (`fnlwgt` dahil) birebir aynı olan `52` kopya satır ayrım öncesinde temizlenmiş ve `48.790` tekil kayıtla çalışılmıştır.
* **Eksik Değerler:** Veri setinde `?` karakteriyle gizlenmiş eksikler yalnızca 3 kategorik sütunda yer almaktadır: `occupation` (%5.75), `workclass` (%5.73) ve `native-country` (%1.75).
* **Hedef Dağılımı (Temizlenmiş Veri):** `%76.06` `<=50K` (`37.109` kayıt) ve `%23.94` `>50K` (`11.681` kayıt) — Tüm temizlenmiş veri Negatif/Pozitif oranı `3.1769` *(eğitim kümesi oranı: `3.1766`)*.

![Hedef ve Eğitim Düzeyine Göre Gelir](figures/01_hedef_ve_egitim_gelir.png)
![Yaş ve Çalışma Süresine Göre Gelir](figures/02_yas_calisma_saati_gelir.png)

---

## 3. Yöntem
* **Veri Ayrımı:** Tüm ön işleme adımlarından **önce** `%60 Eğitim (29.274)` / `%20 Doğrulama (9.758)` / `%20 Test (9.758)` oranında, sınıf dengesini koruyacak biçimde (`stratify=y`, `random_state=42`) ayrılmıştır. **Test kümesi tüm model, hiperparametre, sınıf ağırlığı ve karar eşiği seçim sürecinde kilitli tutulmuştur.**
* **Data Leakage ve Gereksiz Sütun Kontrolü:**
  * `fnlwgt`: Nüfus sayımı örnekleme ağırlığıdır; bireysel tahmin anında bilinmez → **modelden çıkarıldı**.
  * `education`: Sıralı sayısal `education-num` sütunuyla `1:1` aynı bilgiyi taşıdığı için mükerrerliği önlemek adına → **modelden çıkarıldı**.
* **Preprocessing (`Pipeline` & `ColumnTransformer`):** Yalnızca `X_train` üzerinde `fit` edilmiştir.
  * *Sayısal özellikler:* `SimpleImputer(strategy="median")` + (doğrusal modellerde) `StandardScaler()`.
  * *Kategorik özellikler:* `SimpleImputer(strategy="most_frequent")` + `OneHotEncoder(handle_unknown="ignore")`.
* **Feature Engineering:** Tahmin anında bilinen alanlardan `net_capital` (`capital-gain - capital-loss`), sağa çarpık sermaye sütunları için `capital_gain_log` / `capital_loss_log` (`log1p`) ve haftalık çalışma saati grubu `hours_bucket` (`<35`, `35-44`, `45+`) üretilmiştir.
* **Çapraz Doğrulama, Sınıf Dengesizliği ve Karar Eşiği Kararlılığı:**
  * `X_train` üzerinde `StratifiedKFold(n_splits=5)` ve `RandomizedSearchCV` (`scoring="f1"`) uygulanmıştır.
  * Sınıf dengesizliğine yönelik `class_weight="balanced"` (Logistic Regression) ve eğitim kümesinden hesaplanan **`scale_pos_weight = 3.1766`** (XGBoost) modelleri kurulmuştur.
  * `X_val` üzerinde **Max F1 (`t* = 0.37`)** ve **Max F2 (`t_f2* = 0.15`)** eşikleri belirlenmiş; ardından yalnızca **`X_train`** üzerinde (`X_val` ve `X_test` tamamen bağımsız tutularak) yapılan **5-Fold CV eşik kararlılık kontrolü** ile fold bazlı optimal eşiklerin **`0.372 ± 0.043`** aralığında toplandığı ve sabit `t* = 0.37` eşiğinin tüm fold'larda varsayılan `0.50` eşiğinden daha yüksek ve daha kararlı F1 (`0.7278 ± 0.0027` vs `0.7139 ± 0.0091`) ürettiği doğrulanmıştır.

---

## 4. Sonuçlar

### 4.1 Eğitim Kümesi 5-Katlı Çapraz Doğrulama (`5-Fold Stratified CV`)

| Model | 5-Fold CV F1 (Ort ± Std) | 5-Fold CV ROC-AUC (Ort ± Std) |
| :--- | :---: | :---: |
| **Logistic Regression (Baseline +FE)** | `0.6631 ± 0.0097` | `0.9099 ± 0.0037` |
| **Random Forest (+FE)** | `0.6709 ± 0.0078` | `0.9193 ± 0.0028` |
| **XGBoost (Temel +FE)** | **`0.7139 ± 0.0080`** | **`0.9276 ± 0.0037`** |

### 4.2 Doğrulama Kümesi (Validation) Model, Ağırlıklandırma ve Eşik Karşılaştırması

| Model / Strateji | Eşik (`t`) | Accuracy | Precision | Recall | F1-Score | F2-Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **DummyClassifier (Çoğunluk Sınıfı)** | 0.50 | 0.7606 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.5000 |
| **Logistic Regression (Baseline +FE)** | 0.50 | 0.8573 | 0.7471 | 0.6109 | 0.6722 | 0.6340 | 0.9122 |
| **Logistic Regression (`class_weight="balanced"` +FE)** | 0.50 | 0.8127 | 0.5737 | 0.8463 | 0.6838 | 0.7729 | 0.9120 |
| **Random Forest (+FE)** | 0.50 | 0.8691 | **0.8062** | 0.5967 | 0.6859 | 0.6295 | 0.9229 |
| **XGBoost (Temel +FE)** | 0.50 | 0.8746 | 0.7731 | 0.6738 | 0.7200 | 0.6916 | 0.9318 |
| **XGBoost (Tuned +FE) — Varsayılan Eşik** | 0.50 | **0.8748** | 0.7777 | 0.6678 | 0.7186 | 0.6872 | 0.9320 |
| **XGBoost (Tuned +FE) — Max F1 *(Ana Seçim)*** | **0.37** | 0.8622 | 0.6901 | 0.7701 | **0.7279** | 0.7527 | 0.9320 |
| **XGBoost (Tuned + `scale_pos_weight=3.1766`)** | 0.50 | 0.8365 | 0.6114 | 0.8707 | 0.7183 | 0.8026 | **0.9322** |
| **XGBoost (Tuned +FE) — Max F2 Eşiği** | 0.15 | 0.7942 | 0.5409 | **0.9285** | 0.6836 | **0.8121** | 0.9320 |

![Model Karşılaştırması](figures/03_model_karsilastirma.png)
![Karar Eşiği ve Precision-Recall Analizi](figures/06_threshold_ve_pr_analizi.png)

### 4.3 Nihai Test Kümesi Sonucu (`Train + Validation` Yeniden Eğitimi Sonrası Tek Seferlik Ölçüm)

| Nihai Çalışma Noktası (`Train + Val` Eğitimi) | Eşik (`t`) | Accuracy | Precision | Recall | F1-Score | F2-Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1) Precision Odaklı Referans (`XGBoost Tuned`)** | 0.50 | **0.8714** | **0.7759** | 0.6507 | 0.7078 | 0.6724 | **0.9275** |
| **2) Ana Dengeli Seçim — Max F1 (`XGBoost Tuned`)** | **0.37** | 0.8600 | 0.6908 | 0.7517 | **0.7200** | 0.7387 | **0.9275** |
| **3) Yüksek Recall — Sınıf Ağırlıklı (`scale_pos_weight=3.1766`)** | 0.50 | 0.8307 | 0.6031 | **0.8566** | 0.7078 | 0.7902 | **0.9275** |
| **4) Agresif Ön Tarama — Max F2 (`XGBoost Tuned`)** | 0.15 | 0.7908 | 0.5365 | **0.9272** | 0.6797 | **0.8094** | **0.9275** |

---

## 5. Değerlendirme, Hata Analizi ve Sınırlılıklar

* **Test Confusion Matrix Karşılaştırması (`9.758` test kaydı):**
  * **Ana Dengeli Seçim (`Max F1`, `t* = 0.37`):** `TN = 6.636` | `FP = 786` | `FN = 580` | `TP = 1.756` (`Recall = %75.17`)
  * **Sınıf Ağırlıklı Yüksek Recall (`scale_pos_weight = 3.1766`):** `TN = 6.105` | `FP = 1.317` | `FN = 335` | `TP = 2.001` (`Recall = %85.66`)

![Test Confusion Matrix](figures/04_confusion_matrix_test.png)
![Feature Importance](figures/05_feature_importance.png)

* **Tüm Hata Kümesinin Nicel Analizi (`n=786 FP` ve `n=580 FN`):**
  * *Yanlış Pozitifler (`n=786`):* Tüm FP'lerin `%95.0`'i evli (`Married-civ-spouse`, tüm testte `%46.1`), `%47.7`'si haftada 45+ saat çalışan, `%41.5`'i lisans+ eğitimli ve `%38.2`'si yönetici/uzman pozisyonundadır; `%99.5`'inde sermaye kazancı `0`'dır.
  * *Yanlış Negatifler (`n=580`):* Tüm FN'lerin `%68.4`'ü evli ve medyan yaşı `40.0`'tır *(notebook'ta ayrıca incelenen 5 uç örnek yalnızca en düşük olasılıklı vakaları göstermektedir)*. FN'leri doğru pozitiflerden (`TP`) ayıran temel nicel farklar; sermaye kazancı `0` oranının `%99.5` olması (`TP`'de `%73.0`), lisans+ oranının `%21.0` (`TP`'de `%60.1`) ve yönetici/uzman oranının `%22.6` (`TP`'de `%57.8`) düzeyinde kalmasıdır.
  * *Olası Açıklama Sınırı:* Veri setinde iş deneyimi (kıdem yılı), coğrafi konum/yaşam maliyeti veya alt sektör gibi bilgilerin yer almaması, benzer profillerin gelir açısından ayrıştırılmasını zorlaştıran olası etkenlerden biri olabilir; ancak bu hipotez mevcut veriyle doğrudan doğrulanamamaktadır.
* **Çoklu Grup Adalet (Fairness) Bulgu Özeti (`Validation`, `n >= 200`):**
  * `sex`, `race` ve `native-country` çıkarıldığında genel doğrulama F1 skoru korunmakta (`0.7279` → `0.7333`); `Female` Recall değeri (`%67.6` → `%70.5`) ve `Black` Recall değeri (`%63.1` → `%69.4`) iyileşmektedir.
  * Buna karşın `relationship` (`Husband`/`Wife`), meslek ve çalışma saati gibi dolaylı değişkenler (proxy features) nedeniyle `sex`, `race` (`Asian-Pac-Islander` Precision `%53.2` vs `White` `%69.8`) ve `age_group` (`17-30` Recall `%58.2` vs `46-60` Recall `%80.7`) kırılımlarındaki farklar sürmektedir.
* **Sınırlılıklar:**
  1. **1994 Veri Dönemi, Coğrafya ve Uygulama Sınırı:** 1994 ABD verisine dayanan bu model **gerçek bir kredi veya finansal başvuru sürecine doğrudan uygulanamaz**; farklı dönemlerde ve alt gruplarda yeniden değerlendirme gerektirir.
  2. **Nedensellik:** Yüksek özellik önemi neden-sonuç ilişkisi göstermez.

---

## 6. Çalıştırma

```bash
# 1. Gerekli paketleri yükleyin
pip install -r requirements.txt

# 2. Notebook'u başlatın (Restart & Run All ile baştan sona çalıştırılabilir)
jupyter notebook notebooks/threshold50_model_karsilastirma.ipynb
```

### Klasör Yapısı
```text
threshold50/
├── data/
│   ├── adult.csv                                 # Birleştirilmiş ve başlıklandırılmış veri seti (48.842 satır)
│   ├── adult.data                                # Orijinal UCI eğitim verisi
│   ├── adult.test                                # Orijinal UCI test verisi
│   └── adult.names                               # Veri sözlüğü ve değişken açıklamaları
├── notebooks/
│   └── threshold50_model_karsilastirma.ipynb     # Çalıştırılmış uçtan uca analiz ve model karşılaştırma notebook'u
├── figures/                                      # Otomatik üretilen 6 adet EDA, PR/Threshold ve değerlendirme grafiği
├── requirements.txt
└── README.md
```
