# Tevzi — Aşama 3 Değerlendirme Protokolü

**Tarih:** 12 Kasım 2026 — **hiçbir Aşama 3 modeli eğitilmeden önce yazıldı** (git commit zamanı kayıt olarak geçerlidir).
**Kod:** `src/tevzi/eval/metrics.py` (7 birim testi: `tests/test_metrics.py`)
**İlgili:** `docs/PROJE_PLANI.md` Bölüm 7 (birincil/ikincil metrikler), `docs/LITERATUR_NOTLARI.md` Bölüm 7.

İstisna: M3 (grup tarihçesi dizisi) denemesi bu protokolden önce, kendi önceden yazılmış ölçütüyle yapıldı ve kapandı (LITERATUR 7.2).

---

## 1. Veri kullanımı
- Model eğitimi: eğitim dönemi (gün 19–45), purge edilmemiş işler.
- Model seçimi, hiperparametre ve tüm Aşama 3 kararları: **yalnız doğrulama dönemi** (gün 45–52).
- **Test dönemi (gün 52+) Aşama 3 boyunca kapalı.** Yalnız Aşama 3 sonunda, seçilmiş son modellerle bir kez değerlendirilir.
- Eşikler ve ölçekleyiciler yalnız eğitim döneminden hesaplanır.

## 2. Metrikler
| Hedef | Metrik | Rol |
|---|---|---|
| Süre (log1p s) | **SJF pişmanlığı** (`sjf_regret`) | **Model seçimi** |
| | log-MAE, aynı saatte gelen işlerde Kendall τ | Birincil, raporlanır (plan 7.1) |
| | RMSE, R², Spearman ρ, `sjf_gap_closed` | İkincil |
| GPU oranı, bellek oranı | MAE + az tahmin oranı | Model seçimi ve birincil |
| | Ortalama eksik tahmin, sıfır / pozitif ayrımında MAE | İkincil (hurdle değerlendirmesi) |

**SJF pişmanlığı:** İşler gönderildikleri saate göre gruplanır. Her grupta tahmin edilen süreye göre (en kısa önce; eşitlikte geliş sırası) tek sunucuda art arda çalıştırılır. Toplam tamamlanma süresi, gerçek sürelerle yapılan sıralamanın (kâhin) toplamına bölünür. 1,00 mükemmel; küçük daha iyi. `sjf_gap_closed` = geliş sırası (FIFO) ile kâhin arasındaki farkın kapatılan oranı.

## 3. Model seçim kuralı (karar g)
1. Süre modelleri doğrulamada **SJF pişmanlığına** göre seçilir.
2. Kullanım modelleri doğrulamada **MAE** ile seçilir; az tahmin oranı birlikte raporlanır. MAE farkı gürültü içindeyse az tahmin oranı düşük olan seçilir.
3. Aşama 4–5'te her yaklaşımın son adayları (≤ 3) doğrulama döneminde **simüle JCT** ile yeniden karşılaştırılır. Vekil ölçüt ile simüle JCT farklı sıra verirse **simüle JCT kazanır** ve tutarsızlık raporlanır.
4. Bilinen sınırlılık: doğrulamada > 1 günlük işlerin ~%33'ü purge edildiği için vekil ölçüt uzun işleri eksik görür → `rt_ge_1d` alt kümesi ayrıca raporlanır; 3. madde bunu telafi eder.

## 4. Tohumlar ve karşılaştırma kuralı
- Her model **5 tohum** (0–4).
- İki model eşleştirilmiş karşılaştırılır (aynı tohum = bir çift; `paired_comparison`). Gürültü = **eşleştirilmiş farkın** tohumlar arası yayılımı.
- B, A'dan **daha iyi** sayılır ancak: (i) ortalama eşleştirilmiş iyileşmenin %95 t-aralığı sıfırı içermiyorsa **ve** (ii) göreli kazanç ≥ **%1** ise. (%1: M3 denemesinde bilginin olamayacağı alt kümede bile ~%0,3–1,1 fark görüldü.)
- Raporlarda ortalama ± std ve güven aralığı birlikte verilir.

## 5. Değerlendirme alt kümeleri (`make_subsets`)
`all`, `no_burst` / `burst` (gün 59–60, yalnız testte), `hist_none` / `hist_some` (grup tarihçesi), `busy` / `calm` (gönderilme anında işin havuzundaki `pool_pressure` ≥ eğitim döneminin %75'lik değeri), `rt_ge_1h`, `rt_ge_1d`, `full_coverage` (`usage_coverage == 1`), havuz başına (`pool_ALL`, `pool_P100`, `pool_T4`, `pool_V100`, `pool_V100M32`), `pool_V100_busy` (V100 veya V100M32 ve busy).

## 6. Önceden adlandırılmış hipotezler ("iyi sonuç beklenen yerler")
Sonuçlar görülmeden yazıldı. Her biri doğrulamada test edilir, testte bir kez raporlanır; sonuç ne çıkarsa raporlanır.

| # | Hipotez | Başarı ölçütü |
|---|---|---|
| **H1** | Kullanım tahmini, "kullanım = talep" varsayımından (oran = 1) çok daha iyi | GBM'in GPU ve bellek oranı MAE'si, sabit 1 tahmininin MAE'sinin yarısından küçük |
| **H2** | Tahminli sıralama geliş sırasından belirgin şekilde iyi | Seçilen süre modelinin `sjf_gap_closed` ≥ 0,5 |
| **H3** | M2'nin katkısı koşullu: kalabalık üst seviye havuzlarda daha büyük | Hem 1b vs 1 (GBM) hem 3 vs 2 (DL) için: `pool_V100_busy` alt kümesinde §4 kuralına göre anlamlı iyileşme **ve** göreli kazanç `all`'dakinden büyük. Süre (SJF pişmanlığı) ve kullanım (MAE) ayrı ayrı raporlanır |
| **H4** | Adaptif birleştirme M2'ye kalabalıkta daha fazla ağırlık veriyor | Doğrulamada M2 gating ağırlığı ile `pool_pressure` arasında Spearman ρ > 0 ve %95 güven aralığı sıfırı içermiyor |

Ek (Aşama 4–5): M2'nin değerinin küme sıkışıklığıyla artıp artmadığı, simülatörde küçültülmüş kümelerle ayrıca test edilecek (ölçüt o aşamada sonuçlardan önce yazılacak).


---

## 7. Final eki (21.12.2026) — hiçbir derin öğrenme modeli eğitilmeden ve test açılmadan önce yazıldı
Neden: ders final rehberi 5 kronolojik değerlendirme ve eşleştirilmiş istatistik istiyor. Bu ek, çeliştiği yerde §1 ve §4'ün yerine geçer.

**7.1 Beş kronolojik pencere (genişleyen eğitim).** Test dönemi (gün 52–69) beş eşit, ardışık pencereye bölünür:

| Pencere | Eğitim | İç doğrulama | Test |
|---|---|---|---|
| 1 | 19–45 | 45–52 | 52–55,4 |
| 2 | 19–48,4 | 48,4–55,4 | 55,4–58,8 |
| 3 | 19–51,8 | 51,8–58,8 | 58,8–62,2 (patlamanın tamamı) |
| 4 | 19–55,2 | 55,2–62,2 | 62,2–65,6 |
| 5 | 19–58,6 | 58,6–65,6 | 65,6–69 |

- İç doğrulama her pencerede testten önceki son 7 gün. Purge her sınırda uygulanır.
- Ölçekleyici, kategori eşlemesi ve modeller her pencerede yalnız o pencerenin eğitim verisiyle yeniden fit edilir.
- Mimari, hiperparametre ve hedef yapısı kararları yalnız pencere 1'in iç doğrulamasında (gün 45–52) verilir ve dondurulur. Diğer pencerelerin iç doğrulaması yalnız early stopping ve late füzyon ağırlığı α için kullanılır.
- Test pencereleri kararlar dondurulduktan sonra bir kez değerlendirilir. Patlama dahil/hariç ayrıca raporlanır.

**7.2 Metrikler.** Süre için saniye biriminde MAE, RMSE, R² eklenir; `sjf_regret` ve log-MAE korunur. Pencere başına değer, ortalama ± SD ve pooled sonuç ayrı verilir. Ana metriğin kesin seçimi 3.4'te, DL sonuçlarından önce yazılacak.

**7.3 İstatistik.** Ana karşılaştırma: iç doğrulamada seçilen füzyon modeli vs iç doğrulamada seçilen en iyi tek modalite. İkinci: gated vs sabit 0,5/0,5. Zaman bloklu eşleştirilmiş bootstrap (2000 tekrar), %95 GA, birden çok testte Holm. Tohumlar arası yayılım yalnız eğitim kararlılığı olarak raporlanır. Blok uzunluğu ve tohum sayısı test açılmadan önce sabitlenecek.

---

## 8. Aşama 3.4 karar ölçütleri (21.12.2026, sonuçlardan önce)
Araç: GBM, 3.3'te seçilen `best_params`; eğitim gün 19–45, karar yalnız doğrulama (45–52). Özellikler: süre "1", kullanım "1-nouser". Notebook: `06_target_structure.ipynb`.

**8.1 Final ana metriği:** çalışma süresinde **MAE, dakika**. Yanında RMSE, R², log-MAE ve `sjf_regret`. Gerekçe: rehber orijinal birimde MAE öneriyor; log ölçekte L1 kayıp medyanı hedeflediği için bu metrikle uyumlu. H2 ve H3 kayıtlı oldukları metrikle (`sjf_regret`) test edilmeye devam eder; 3.3 kararları değişmez. GPU ve bellek oranı ikincil hedeflerdir (MAE + az tahmin oranı).

**8.2 Adım 1 — kayıp ve ölçek.** Adaylar (referans = 3.3'teki L2):
- Süre: `log_l2` (referans), `log_l1`.
- GPU oranı: `ratio_l2` (referans), `ratio_l1`, `log_l2`, `log_l1` (log1p oran), `hurdle` (P(>0) < 0,5 ise 0, değilse pozitiflerde log1p + L1 tahmini).
- Bellek oranı: `ratio_l2` (referans), `ratio_l1`, `log_l2`, `log_l1`, `gb_l2`, `gb_l1` (log1p mutlak GB; tarihçe oranı × talep GB özelliği eklenir; tahmin orana çevrilir). Hepsi oran ölçeğinde MAE ile kıyaslanır, GB MAE'si de raporlanır.

Kural: tohum 0 ile eleme; referans + en iyi 2 aday 5 tohuma tamamlanır. En düşük ortalama MAE'li aday, referansa karşı §4 kuralını (eşleştirilmiş CI sıfırı içermez **ve** ≥ %1) sağlarsa seçilir; sağlamazsa referans kalır. İki finalist de referansı geçer ve aralarındaki fark §4 kuralını sağlamazsa: kullanımda az tahmin oranı düşük olan, sürede MAE'si düşük olan. Süre için ek koşul: `sjf_regret` referanstan %1'den fazla kötü olamaz.

**8.3 Adım 2 — etiket ve özellik (adım 1'in kazananı üzerinde, her biri tek değişiklik).**
- 60 sn altı işlerin kullanım etiketlerini eğitimde maskeleme: ≥ 60 sn doğrulama işlerinde §4 kuralıyla iyileşme **ve** tüm işlerde kötüleşme ≤ %2 ise kabul; aksi halde etiketler kalır. Her durumda `rt_ge_60s` alt kümesi raporlanır.
- `is_default_mem` (varsayılan bellek talebi göstergesi): bellekte §4 kuralıyla iyileşme varsa eklenir.
- **Tarihçeden sapma hedefi (`resid`; adım 1 sonuçları görüldükten sonra, adım 2 sonuçlarından önce eklendi, 21.12):** süre ve bellekte model, hedefin kendisi yerine log ölçekte (hedef − tarihçe tahmini) farkını öğrenir; tahminde tarihçe geri eklenir. Tarihçe tahmini: grup → kullanıcı → eğitim medyanı. Gerekçe: adım 1'de tarihçeli işlerde basit tarihçe GBM'i geçti. Ölçüt: tüm işlerde §4 kuralı; süre için `sjf_regret` referanstan %1'den fazla kötü olamaz.
- Aynı hedefte birden çok değişiklik kabul edilirse birleşimi de 5 tohumla eğitilir; ortalama MAE'si en iyi tek değişiklikten kötü değilse (sürede `sjf_regret` koşuluyla) birleşim, aksi halde en iyi tek değişiklik seçilir.
- Uç etiketler silinmez. (Sonuç, 21.12: adım 2'nin hiçbir değişikliği kabul edilmedi; hedef yapısı dondu: süre log1p + L2, GPU hurdle, bellek log1p GB + L2.) Tarihçe özelliklerindeki uç değer dönüşümü ağaç modellerini etkilemediği için 3.5'te (DL ölçekleme) ele alınır.

## 9. Aşama 3.5–3.6 tek modalite DL modelleri: ortak kurallar (22.12.2026, hiçbir DL modeli eğitilmeden önce)
Notebook: `07_m1_models.ipynb` (M1), sonra M2 için ayrı notebook. Veri: pencere 1 (eğitim 19–45, iç ayrım gün ≥ 41, doğrulama 45–52).

**9.1 Girdi (M1).** 42 sayısal M1 sütunu + `grp_mem_gb`, `usr_mem_gb` (tarihçe oranı × talep GB; GBM bellek modeliyle aynı bilgi) → `NumericScaler` (3.2 kuralı) → standart değerler **[−6, 6] aralığına kırpılır** (yeni adım; EDA B12/A2: `usr_gpu_mean` z 23). Dört kategorik özellik (`user` dahil) embedding ile; boyut min(16, (düzey + 1) // 2).

**9.2 Tek ağ, üç hedef (multi-task).** Ortak gövde + 4 çıkış: süre (log1p, L2), GPU sıfır mı (BCE), pozitif GPU miktarı (log1p, L1), bellek (log1p GB, L2). Kullanım etiketi olmayan işler kullanım kayıplarına girmez. Her kayıp, eğitimdeki sabit tahminin kaybına bölünür; ağırlıklar süre 1, bellek 1, GPU'nun iki parçası 0,5'er. Tahmin 3.4'teki gibi geri çevrilir (GPU: P(>0) < 0,5 ise 0). Gerekçe: rehber modalite başına model sayar; ortak girdi argümanı (EDA A5). Tek görevli ağlarla kıyas 3.9'da isteğe bağlı.

**9.3 Eğitim.** AdamW, LR 1e-3, weight decay 1e-5, batch 1024, en çok 40 epoch. Early stopping iç ayrımda (gün ≥ 41) toplam normalize kayıpla, sabır 4; ardından tüm eğitim verisiyle aynı tohum ve en iyi epoch sayısıyla yeniden eğitim (GBM'deki gibi). Kayıp eğrileri, parametre sayısı, eğitim ve çıkarım süresi, donanım kaydedilir.

**9.4 Hiperparametre ve seçim.** Model başına 4 ayar (MLP: genişlik {256, 512} × derinlik {2, 3}, dropout 0,1), tohum 0. Seçim skoru: doğrulama `all` alt kümesinde üç hedefin MAE'sinin GBM'in 5 tohum ortalama MAE'sine oranının ortalaması (süre dakika, GPU oran, bellek oran); küçük olan seçilir. Seçilen ayar 5 tohuma tamamlanır. GBM ve basit tarihçeye karşı eşleştirilmiş fark (§4) **raporlanır**; bu bir kabul/ret kararı değil, karşılaştırma satırıdır.

**9.5 FT-Transformer (23.12; MLP sonucu görüldükten sonra, FT sonuçlarından önce).** Her sayısal özellik ve her kategorik özellik bir token (d boyutlu) + CLS token; pre-norm Transformer encoder (8 head, FFN 2d, GELU, dropout 0,1); CLS çıkışı → LayerNorm → ReLU → 4 çıkış. Ayarlar: d {64, 128} × katman {2, 3}. **LR 1e-4** (Gorishniy ve ark. 2021 varsayılanı; Transformer'lar 1e-3'te kararsız olabilir), weight decay 1e-5; diğer her şey §9.2–9.4. MLP'nin ayarları ve sonucu değişmez; MLP'nin erken durması (en iyi epoch 3–10) gözlem olarak raporlanır, MLP için ek arama yapılmaz.

**9.6 İkinci tabular Transformer: TabTransformer (23.12; FT sonuçlarından sonra, TabTransformer sonuçlarından önce).** SAINT yerine TabTransformer (Huang ve ark. 2020; rehber 3.1 alternatif olarak anıyor). Gerekçe: SAINT'in satırlar arası dikkati bir işin tahminini aynı batch'teki diğer işlere bağlar; doğrulama/test batch'inde aynı pencerenin **sonraki** işleri de bulunacağından zamansal sızıntı riski ve batch'e bağlı tahmin oluşur. Ayrıca FT L4'te koşu başına ~8–25 dk sürdü. Mimari: 4 kategorik özellik token'ı → pre-norm Transformer encoder (8 head, FFN 2d, GELU, dropout 0,1) → bağlamsal token'lar düzleştirilir + LayerNorm'lu sayısal özellikler → MLP (512, 256; ReLU, dropout 0,1) → 4 çıkış. Ayarlar: d {32, 64} × katman {2, 4}. LR 1e-4; diğer her şey §9.2–9.4.

## 10. Aşama 3.6 yalnız M2 modelleri (25.12.2026, hiçbir M2 modeli eğitilmeden ve aşağıdaki kuyruk kontrolü çalıştırılmadan önce)
Notebook: `08_m2_models.ipynb`; ortak araçlar `src/tevzi/models/dl.py` (notebook 07'deki eğitim döngüsünün aynısı). Pencere 1; hedefler, kayıp, eğitim, seçim skoru ve tohumlar §9.2–9.4 ile aynı. "Sonuç" satırları sonradan eklendi.

**10.1 Girdi.** Yalnız M2 tensörü (25 adım × 11 kanal). Havuz adı, saat ve talep gibi M1 bilgileri girdiye eklenmez (havuz kanalları işin kendi havuzundan geldiği için havuz bilgisi dolaylı olarak vardır).

**10.2 Kanal ölçekleme (EDA D1).** Yalnız eğitim satırlarında fit: kanalın çarpıklığı > 2 ise x → log1p(x / s), s = eğitimdeki pozitif değerlerin medyanı; sonra kanal başına standardizasyon; sonra [−6, 6] kırpma. Düz log1p yetmiyordu, çünkü `pool_pressure` medyanı 0,03 ve log1p bu bölgede neredeyse doğrusal.

**10.3 Baskı kanallarının kuyruğu (EDA D6).** Aday: `pressure` ve `pool_pressure` payında, gönderilme ve başlama zamanı bilinen **tüm** işler (durumdan bağımsız), yalnız Terminated değil. Gerekçe: bir işin ileride başarısız olacağı kuyruktayken bilinmez; yalnız Terminated işleri saymak hem yükü eksik gösterir hem gelecekteki bilgiyle seçim yapar. Doluluk kanalları değişmez (Failed bitişleri kayıtsız).
Ölçüt, tahmin hedefleri kullanılmadan, yalnız eğitim döneminde: havuz içi Spearman(`pool_pressure`, bekleme). Aday kabul edilir ancak (i) V100 ve V100M32 ortalaması artarsa **ve** (ii) beş havuzun hiçbirinde 0,02'den fazla düşmezse. Aksi halde eski tanım kalır.
`busy` / `calm` alt kümeleri ve 0,0665 eşiği **eski** `pool_pressure` ile kalır (kayıtlı tanım). Kabul edilirse simülatörde (Aşama 4) bu kuyruğun nasıl üretileceği ayrıca çözülür; 3.3'teki 1b yeniden eğitilmez.
**Sonuç (25.12): RET, eski tanım kaldı.** ρ değişimi: V100 −0,033 (0,372 → 0,340), V100M32 +0,030 (0,380 → 0,410), ALL +0,003, P100 −0,008, T4 −0,008; V100/V100M32 ortalaması −0,0016. İki koşul da sağlanmadı.

**10.4 Modeller (her biri 4 ayar, tohum 0; seçilen 5 tohum).**
- **TCN** (Transformer dışı; Bai ve ark. 2018): nedensel, genişleyen evrişim blokları, çekirdek 3, dropout 0,1; son adımın çıktısı → 4 çıkış. Kanal {32, 64} × seviye {3, 4} (alıcı alan 29 / 61 adım ≥ 25). LR 1e-3.
- **PatchTST** (Nie ve ark. 2023): kanal bağımsız, yama uzunluğu {4, 8} (adım = yarısı) × d {32, 64}, 2 katman, 8 head. LR 1e-4. Özgün modeldeki örnek başına normalizasyon (RevIN) **kullanılmaz**: serinin seviyesini siler, bizde ise bilgi seviyededir (küme ne kadar dolu).
- **Time Series Transformer** (Zerveas ve ark. 2021): her adım bir token, öğrenilen konum kodu, d {32, 64} × katman {2, 3}, 8 head; tüm token çıktıları düzleştirilir → 4 çıkış. LR 1e-4.
- bf16 autocast ve büyük batch kullanılmaz (diziler kısa; 3.5 ile aynı koşullar).

**10.5 Referanslar.** GBM (M1) ve tarihçeye ek olarak: `constant` = ağın hiç bilgi olmadan vereceği sabit (kayıpla uyumlu); `pool_constant` = aynısı, havuz başına. M2'nin bilgi taşıdığı ancak `constant`'a karşı §4 kuralıyla, **küme durumu** bilgisi taşıdığı ancak `pool_constant`'a karşı §4 kuralıyla söylenir. Beklenti (sonuçlardan önce): yalnız M2 modelleri GBM'in açık ara gerisinde, `pool_constant`'a yakın (EDA C5).

**10.6 N = 0 ablasyonu.** Yalnız gönderilme anı görüntüsüyle (11 kanal) MLP (genişlik 256, derinlik 2, LR 1e-3; ayar aranmaz), 5 tohum. Seçilen en iyi M2 modeline karşı §4: pencere ek bilgi taşıyor mu.

**10.7 Füzyona girecek M2 encoder'ı.** 5 tohum ortalama seçim skoru en düşük olan. En iyi iki model arasındaki fark §4 kuralını sağlamazsa parametre sayısı az olan.
**Sonuç (25.12):** TST 2,3662, PatchTST 2,3802, TCN 2,3955; TST ile PatchTST farkı +%0,59, CI [−0,027, +0,055] → eşit → parametresi az olan **PatchTST `patch8_d32`** (26.084'e karşı 109.316).

**10.8 Alt kümeler ve ek ölçüler.** `all`, `rt_ge_60s`, `hist_none`, `hist_some`, `busy`, `calm`, `pool_V100M32`, `pool_V100_busy`; süre için ayrıca büyük hata payı (|log hata| > 1) ve Spearman ρ. Bunlar seçimde kullanılmaz.

## 11. Aşama 3.7–3.8 füzyon modelleri (25.12.2026, hiçbir füzyon modeli eğitilmeden önce)
Notebook: `09_fusion_models.ipynb`; modeller `src/tevzi/models/fusion.py`. Pencere 1; hedefler, kayıp, eğitim, seçim skoru ve tohumlar §9.2–9.4 ile aynı. Test kapalı.

**11.1 Encoder çifti.** Dört füzyonda da aynı çift. M2: PatchTST `patch8_d32` (§10.7). M1: §10.7'deki kuralın aynısı (5 tohum ortalama seçim skoru en düşük olan; ilk iki arasındaki fark §4'ü sağlamazsa parametresi az olan). Dürüstlük notu: bu kural yazılırken M1 sonuçları (3.5) biliniyordu; kural M2 için önceden yazılmış olanın aynısıdır. Bilinen ortalamalarla skorlar TabTransformer ~1,054, FT ~1,080, MLP ~1,104; TabTransformer'ın parametresi FT'den az olduğu için iki yoldan da **TabTransformer `tab_d32_l2`** çıkar. İki encoder da d = 32, 2 katman, 8 head. Encoder'lar önceden eğitilmez, her füzyon modeli baştan uçtan uca eğitilir.

**11.2 M1 token'ları.** 4 kategorik token (TabTransformer encoder çıkışı) + 5 sayısal grup token'ı (talepler, iş yapısı, grup tarihçesi, kullanıcı tarihçesi, zaman; her grup kendi doğrusal katmanıyla d = 32'ye) = 9 token. M2 token'ları 11 kanal × 6 yama = 66. PatchTST kanallar arasında ağırlık paylaştığı için ortak dikkate giren M2 token'larına öğrenilen kanal kodu eklenir. Standart sayısal vektör, TabTransformer'daki gibi son MLP'ye (512, 256) de doğrudan girer.

**11.3 Dört füzyon.**
- **Early:** kodlanmamış M1 token'ları + M2 yama token'ları tek dizi → **ortak** Transformer encoder (d 32, 2 katman) → M1 token'ları + kanal başına ortalama M2 token'ları + sayısal vektör → MLP → 4 çıkış.
- **Cross-attention (intermediate):** iki encoder ayrı; 9 M1 token'ı sorgu, 66 M2 token'ı anahtar/değer (tek yön: iş, küme durumuna bakar) → artık bağlantı + FFN → MLP → 4 çıkış.
- **Gated:** hA = M1 temsili, hB = M2 temsili (256 boyut, LayerNorm); g = sigmoid(W[hA; hB] + b), z = g ⊙ hA + (1 − g) ⊙ hB → 4 çıkış. M2 ağırlığı = 1 − ortalama(g).
- **Late:** ŷ = α·ŷ_M1 + (1 − α)·ŷ_M2; iki tek modalite modelinin (3.5, 3.6) tahminleri. Süre log ölçekte, GPU ve bellek oran ölçeğinde karıştırılır. α her hedef ve tohum için ayrı, {0; 0,05; …; 1} içinden, **yalnız iç ayrımda** (gün 41–45), yalnız gün < 41 ile eğitilmiş modellerin MAE'siyle seçilir (süre dakika); eşitlikte büyük α.

**11.4 Hiperparametre.** Eğitilen üç füzyonda LR 1e-4, weight decay 1e-5. Aranan tek ayar **M2 yolundaki dropout {0,1; 0,3}** (tohum 0); gerekçe: 3.6'da M2 modelleri eğitim dönemini ezberledi. Seçilen ayar 5 tohum. Tek modalite modelleri 4 ayar denemişti; fark füzyonun aleyhinedir, raporda yazılır. Late'te arama α ızgarasıdır.

**11.5 Karşılaştırma ve seçim.** Referans = TabTransformer (aynı M1 encoder'ı, tek fark M2). Her füzyon ona karşı §4 ile: seçim skoru ve üç hedef, `all`. Ana karşılaştırmaya (§7.3) girecek füzyon: 5 tohum ortalama seçim skoru en düşük olan; ilk iki arasındaki fark §4'ü sağlamazsa parametresi az olan (late'te iki modelin toplamı). Late'te α = 1 çıkması "M2 kullanılmıyor" demektir ve öyle raporlanır.
**Ek (25.12, late sonucu görüldükten sonra; gated, cross-attention ve early sonuçları görülmeden önce):** α bütün hedef ve tohumlarda 1 ise late, TabTransformer'ın kendisidir. O durumda dört füzyon tablosunda raporlanır, ama ana karşılaştırmanın (§7.3) ve H3'ün füzyon adayı olamaz; aday kalan üç füzyondan aynı kuralla seçilir. Gerekçe: aksi halde "füzyon vs tek modalite" karşılaştırması bir modeli kendisiyle kıyaslar. Bu ek füzyonun lehine değildir: seçilen aday TabTransformer'dan kötüyse öyle raporlanır.
**Late sonucu (25.12):** α = 1,0 (3 hedef × 5 tohum, 15'te 15) → late = TabTransformer, kazanç %0. M1 encoder kuralı gerçek sayılarla: TabTransformer 1,0535, FT 1,0802, MLP 1,1041; TabTransformer vs FT +%2,47, CI [+0,0032, +0,0501].
**Sonuç (27.12):** TabTransformer'a karşı kazanç: cross-attention +%0,13 (anlamsız), late %0, gated −%0,07 (anlamsız), early −%2,83 (anlamlı kötü). İlk iki (cross, gated) farkı anlamsız → parametresi az olan **cross-attention `cross_drop10`** ana karşılaştırmaya girer.

**11.6 H3 (DL tarafı).** Yaklaşım 2 = TabTransformer, Yaklaşım 3 = §11.5'te seçilen füzyon. Süre (`sjf_regret`), GPU ve bellek (MAE) ayrı ayrı: `pool_V100_busy`'de §4 iyileşmesi **ve** göreli kazancın `all`'dakinden büyük olması. Diğer füzyonlar aynı ölçüyle betimleyici olarak verilir. Ayrıca `busy`, `pool_V100M32`, `hist_none` ve büyük hata payı raporlanır (EDA C5).
**Sonuç (27.12): H3 (DL) desteklenmedi** (doğrulama, üç hedefin hiçbirinde).

**11.7 H4 (gate).** Seçilen gated model, 5 tohum, doğrulama. Spearman ρ(M2 ağırlığı, `pool_pressure`): (i) tohumlar arası %95 t-aralığı ve (ii) tohum ortalaması ağırlık için 6 saatlik bloklarla bootstrap (1000 tekrar) %95 GA; H4 ancak ikisi de sıfırın üstündeyse desteklenir. Havuz içi ρ ayrıca verilir (Simpson riski, EDA C3). Gate ağırlığı nedensel açıklama değildir.
**Sonuç (27.12): H4 desteklendi, etki çok küçük.** Tohumlar arası ρ +0,107, CI [+0,051, +0,163]; blok bootstrap +0,118, CI [+0,064, +0,162]; beş havuzun hepsinde havuz içi ρ pozitif. Ortalama M2 ağırlığı kalabalıkta 0,4391, sakinde 0,4370.

**11.8 Beklenti (sonuçlardan önce).** Hiçbir füzyon süre ve bellekte TabTransformer'ı `all`'da ≥ %1 geçmez; olası kazanç GPU oranında; late'te α süre ve bellekte 1'e yakın, GPU'da en düşük.

**11.9 Ablasyonlar (3.9'da çalıştırılacak, tanımları burada sabit).** A2: cross-attention yerine concat (aynı encoder'lar, kanal başına ortalama M2 token'ları). A3: gate yerine sabit 0,5. İkisi de ilgili füzyonun seçilen dropout değeriyle, 5 tohum.

## 12. Aşama 3.9 ablasyonlar, M2 kontrolü ve test planı (27.12.2026, aşağıdaki hiçbir model eğitilmeden ve test açılmadan önce)
Notebook: `10_ablations.ipynb` (yalnız pencere 1, doğrulama; test kapalı). Yeni kod: `fusion.shuffled_rows`, `metrics.block_bootstrap_gain`. Hedefler, kayıp, eğitim, seçim skoru ve 5 tohum §9.2–9.4 ile aynı. Yeni ayar aranmaz.

**12.1 Ablasyonlar.** A1: yalnız M1 (TabTransformer), yalnız M2 (PatchTST) ve cross-attention; hazır tahminlerden, yeni eğitim yok. A2: `concat_drop10` vs `cross_drop10`. A3: `fixed_drop30` (kapı sabit 0,5) vs `gated_drop30`. Tanımlar §11.9. Karar §4 kuralıyla; seçim skoru ve üç hedef ayrı verilir.

**12.2 M2 kontrolü (`gatedshuf_drop30`).** Neden: 3.7'de gated, kalabalık V100'de süre MAE'sini 80,46 → 65,26 dk indirdi. Bu, sonuç görüldükten sonra fark edildi ve bilgisiz sabit tahmin de orada 74,15 dk veriyor; kazanç M2 bilgisinden değil mimariden gelebilir. Kontrol: aynı gated model, aynı ayar, ama her işe **aynı havuzdan ve aynı veri parçasından** (eğitimin ilk kısmı / iç ayrım / doğrulama) rastgele başka bir işin M2 tensörü verilir. Karıştırma tohum başına ayrıdır; model bu veriyle baştan eğitilir ve değerlendirilir. Havuz kimliği ve M2'nin havuz içi dağılımı korunur, yalnız "bu iş gönderildiğinde küme nasıldı" bilgisi yok olur. Sınır: M2'nin dolaylı taşıdığı zaman bilgisi de (saat, dönem) silinir.

**12.3 V100 kazancının kaynağı: karar kuralı.** Ölçü: `pool_V100_busy`, süre MAE (dakika), §4.
- Bilgi: gated, karıştırılmış kontrolden iyi mi.
- Mimari: karıştırılmış kontrol, TabTransformer'dan iyi mi.
- Yalnız ilki → "M2 bilgisi"; yalnız ikincisi → "mimari"; ikisi → "ikisi birlikte"; hiçbiri → "karar verilemedi". Kontrolün toplam kazancın yüzde kaçına ulaştığı da yazılır.
Bu hüküm doğrulama verisi içindir ve kazanç zaten bu veride keşfedildiği için kanıt sayılmaz; kanıt §12.5'teki H5'tir. Süre MAE'sinde 12 saatlik blok bootstrap aralığı da raporlanır ama hükme girmez (doğrulamada yalnız ~14 blok var).
**Sonuç (27.12): "mimari".** Kalabalık V100 süre MAE: TabTransformer 80,46 → karıştırılmış M2 65,04 → gerçek M2 65,26 dk (kontrol kazancın %101'ine ulaştı). Gerçek vs karıştırılmış −%0,33, CI [−2,00, +1,56]; karıştırılmış vs TabTransformer +%19,2, CI [+7,11, +23,74]. Blok bootstrap: gerçek vs karıştırılmış [−0,99, +0,71], gated vs TabTransformer [−0,20, +50,55]. H5 kayıtlı haliyle yine de test edilecek.

**12.4 Alt kümeler (betimleyici, seçimde kullanılmaz).** §10.8'dekilere ek: `rt_lt_60s`, `gpu_le_0.1`, `hist_one` (grup tarihçesi 1 iş), `top10_users` (eğitim döneminin en çok iş gönderen 10 kullanıcısı), `busy_ALL`; ayrıca büyük hata payı (|log hata| > 1). Çok sayıda hücre olduğu için tek tek yıldızlardan iddia çıkarılmaz.

**12.5 Test pencereleri için kayıtlı hipotez.**

| # | Hipotez | Başarı ölçütü |
|---|---|---|
| **H5** | Gated füzyon, kalabalık V100 / V100M32 havuzlarında süre tahminini **küme durumu bilgisi sayesinde** iyileştirir | Beş test penceresi birleştirilmiş `pool_V100_busy`, süre MAE (dakika): gated hem TabTransformer'dan **hem** karıştırılmış kontrolden iyi; iki karşılaştırmada da blok bootstrap %95 GA sıfırın üstünde ve göreli kazanç ≥ %1 |

H5, notebook 10'un hükmü ne çıkarsa çıksın test edilir ve raporlanır. `constant` ve GBM aynı alt kümede yanına yazılır. `busy` eşiği 0,0665 olarak kalır.

**12.6 Test istatistiği (§7.3'ün boş bıraktıkları).**
- İş başına mutlak hata önce tohumlar üzerinden ortalanır; sonra eşleştirilmiş fark zaman bloklarıyla yeniden örneklenir: **blok 12 saat**, pencere içinde, 2000 tekrar, %95 GA. Gerekçe: havuz baskısının otokorelasyonu 6 saatte 0,52, 12 saatte 0,35; 24 saatlik blok pencere başına yalnız 3–4 blok bırakır. 6 ve 24 saatlik bloklar duyarlılık olarak verilir.
- Doğrulayıcı test ailesi üç testtir, Holm ile düzeltilir: (1) cross-attention vs TabTransformer, tüm işler; (2) gated vs sabit 0,5, tüm işler; (3) H5 (p = iki karşılaştırmanın büyük p'si). (1) ve (2) süre MAE (dakika) ile. Diğer her karşılaştırma betimleyicidir.
- §7.1'deki her pencerede epoch sayısı iç doğrulamada seçilir, sonra model eğitim + iç doğrulama verisiyle aynı tohum ve epoch sayısıyla yeniden eğitilir (§9.3'teki gibi). Ölçekleyici ve kategori eşlemesi, seçimde pencerenin eğitim verisiyle, yeniden eğitimde eğitim + iç doğrulamayla fit edilir.
- **Tohum sayısı (27.12, notebook 10 sonuçlarından ve test açılmadan önce; kullanıcı onayı):** doğrulayıcı testlerde geçen beş model (TabTransformer, cross-attention, gated, sabit 0,5, karıştırılmış kontrol) pencere başına 3 tohum (0–2); diğer modeller 1 tohum (0). Gerekçe: L4 maliyeti (~20 saat); tekrar birimi zaman pencereleri ve bloklarıdır, tohumlar yalnız eğitim kararlılığını gösterir. Tek tohumlu modeller tabloda açıkça işaretlenir.

**12.7 Beklenti (sonuçlardan önce).** A2 ve A3'te anlamlı fark çıkmaz (gate ağırlığı işler arasında neredeyse sabit, SD 0,011). V100 kazancının en az yarısı karıştırılmış kontrolde de görülür, yani mimari payı büyüktür (EDA C5: M2'nin süreyle ilişkisi zayıf).
**Sonuç (27.12):** Seçim skorunda iki ablasyon da anlamsız: A2 (cross vs concat) +%0,08, A3 (gated vs sabit 0,5) +%1,32, CI [−0,019, +0,047]. Beklentiden sapan ikincil ölçüler: cross, concat'ten GPU'da (+%2,48) ve `sjf_regret`'te (+%2,60) iyi; gated, sabit 0,5'ten `sjf_regret`'te iyi (+%1,13). V100 beklentisi tuttu.

**12.8 Uygulama ayrıntıları (27.12, notebook 10 sonuçlarından sonra, hiçbir test penceresi eğitilmeden ve açılmadan önce).** Notebook `11_final_evaluation.ipynb`, kod `src/tevzi/models/windowed.py`.
- **Son eğitim kümesi:** test penceresi başlamadan önce gönderilmiş **ve bitmiş** bütün işler (gün ≥ 19). Seçim aşamasında iç doğrulama başlamadan bitmediği için purge edilen, ama test başlamadan biten işler de buna girer.
- **Kapalı sonuç:** eğitim hücreleri yalnız epoch ve süre yazar. Sonuç hücresi, beş pencerenin bütün koşuları (pencere başına 27) tamamlanmadan açılmaz. Hiçbir ayar test sonucuna bakılarak değiştirilmez; koşu yalnız teknik hata varsa yinelenir ve bu günlüğe yazılır.
- **Kuru deneme:** aynı kod önce doğrulama döneminde (eğitim 19–38, iç doğrulama 38–45, "test" 45–52) 1 epoch ile çalıştırılır (MLP ve GBM tam). Bu sayılar raporlanmaz.
- **Late:** TabTransformer ve PatchTST'nin tohum 0 tahminleri; α, 7 günlük iç doğrulamada, seçim aşamasının en iyi epoch'undaki modellerle seçilir.
- **GBM:** 3.4'te dondurulan hedef yapısı ve ayarlar, tohum 0; ağaç sayısı iç doğrulamada. H3'ün GBM tarafı için M2 anlık görüntülü ikinci GBM de eğitilir.
- **H1–H4'ün testteki hükmü** (§6: testte bir kez raporlanır; Holm ailesine girmez): H1 ve H2 kendi ölçütüyle; H2'nin modeli TabTransformer (doğrulamada en iyi `sjf_regret`), GBM yanına yazılır. H3: `pool_V100_busy`'de 12 saatlik blok bootstrap GA'sı sıfırın üstünde, kazanç ≥ %1 ve `all`'dakinden büyük; `sjf_regret` için saatlik maliyetler yeniden örneklenir. H4: §11.7'deki gibi, 3 tohum ve 6 saatlik blok.
- Pencere tablosu: pencere başına MAE, ortalama ± SD, birleştirilmiş (pooled) değer, tohum sayısı. Patlama dahil ve hariç ayrı verilir.
