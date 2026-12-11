# **PROPOSAL PENELITIAN DATA MINING**

# **Prediksi Keputusan Nasabah dalam Berlangganan Deposito Berjangka Menggunakan Algoritma Decision Tree dan Random Forest**

**Nama		: Muhammad Nafis Fadhil**  
**NIM		: A11.2024.15837**  
---

# **BAB I: PENDAHULUAN**

## **1.1 Topik dan Judul Penelitian**

* **Topik Penelitian:** Penerapan Data Mining pada bidang bisnis dan pemasaran perbankan (*bank direct marketing*) untuk memprediksi keputusan nasabah dalam berlangganan deposito berjangka sekaligus menganalisis faktor-faktor yang berkontribusi terhadap prediksi tersebut.  
* **Judul Penelitian:** *Prediksi Keputusan Nasabah dalam Berlangganan Deposito Berjangka Menggunakan Algoritma Decision Tree dan Random Forest*.

## **1.2 Latar Belakang Permasalahan**

Industri perbankan modern menghadapi persaingan ketat dalam menghimpun dana pihak ketiga guna menjaga likuiditas dan menyalurkan kredit, salah satunya melalui produk deposito berjangka (*term deposit*). Dalam memasarkan deposito berjangka, institusi perbankan umumnya menerapkan strategi pemasaran langsung (*direct marketing*) melalui panggilan telepon (*telemarketing*). Akan tetapi, pelaksanaan kampanye telemarketing secara massal kepada seluruh nasabah tanpa penargetan yang terukur menimbulkan inefisiensi biaya operasional, menyita waktu agen pemasaran, serta berisiko menurunkan kepuasan nasabah akibat panggilan promosi yang dianggap mengganggu.

Pendekatan berbasis data (*data-driven approach*) melalui teknik Data Mining menawarkan solusi untuk mengenali pola karakteristik nasabah yang memiliki kecenderungan tinggi berlangganan deposito berjangka. Dataset rujukan utama dalam permasalahan ini adalah [UCI Bank Marketing Dataset](https://archive.ics.uci.edu/dataset/222/bank+marketing) yang mendokumentasikan 45.211 interaksi kampanye telemarketing dari institusi perbankan di Portugal sebagaimana dipublikasikan oleh [Moro, Cortez, dan Rita (2014)](https://doi.org/10.1016/j.dss.2014.03.001). Karena dataset ini memiliki label keputusan akhir nasabah (y: *yes* atau *no*), permasalahan ini dapat diselesaikan menggunakan pendekatan *supervised learning* melalui klasifikasi sekaligus analisis tingkat kepentingan atribut (*feature importance*).

## **1.3 Urgensi Penelitian**

Penelitian ini memiliki tiga urgensi utama dari sisi metodologis dan praktis:

1. **Kebutuhan Seleksi Nasabah Pra-Kampanye (Bias Variabel duration):** Dokumentasi resmi [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/222/bank+marketing) mencatat bahwa atribut durasi panggilan (duration) sangat mendominasi penentuan kelas target, tetapi nilainya baru diketahui setelah panggilan telepon selesai dilakukan. Banyak penelitian terdahulu tetap memasukkan duration ke dalam model utama sehingga kontribusi faktor profil nasabah (demografi, finansial, dan riwayat kampanye) tertutup oleh durasi panggilan. Oleh sebab itu, sangat mendesak untuk memisahkan pemodelan utama (tanpa duration) agar menghasilkan model yang realistis bagi bank sebelum menghubungi nasabah.  
2. **Ketimpangan Kelas Ekstrem (*Imbalanced Dataset*):** Proporsi nasabah yang berlangganan deposito pada dataset hanya sebesar 11,7% (5.289 data) dibandingkan 88,3% (39.922 data) yang menolak. Evaluasi yang hanya mengandalkan akurasi (*accuracy*) akan menghasilkan kesimpulan yang menyesatkan, sehingga diperlukan perancangan evaluasi multi-metrik (*Precision, Recall, F1-score,* dan *Confusion Matrix*) serta penanganan bobot kelas.  
3. **Kebutuhan Aturan Keputusan yang Transparan sekaligus Stabil:** Pihak manajemen perbankan tidak hanya membutuhkan prediksi kotak hitam (*black-box*), melainkan membutuhkan aturan logika yang mudah dipahami (*interpretable decision rules*) melalui **Decision Tree**, yang divalidasi stabilitas dan konsistensi urutan atribut pentingnya menggunakan metode *ensemble* **Random Forest**.

## **1.4 Rumusan Masalah**

Berdasarkan latar belakang dan urgensi di atas, rumusan masalah penelitian ini adalah:

1. Bagaimana karakteristik nasabah yang berlangganan dan tidak berlangganan deposito berjangka pada dataset Bank Marketing?  
2. Atribut atau faktor apa saja yang paling berkontribusi dalam memprediksi keputusan nasabah berlangganan deposito berjangka (khususnya pada skenario prediksi pra-kampanye tanpa atribut duration dibandingkan dengan skenario yang menyertakan duration)?  
3. Bagaimana kinerja algoritma klasifikasi **Decision Tree** dan **Random Forest** dalam memprediksi keputusan nasabah berlangganan deposito berjangka pada kondisi distribusi kelas yang tidak seimbang?

## **1.5 Tujuan Penelitian**

Tujuan yang ingin dicapai dalam penelitian ini adalah:

1. Mengidentifikasi profil dan karakteristik nasabah berdasarkan keputusan berlangganan deposito berjangka melalui analisis data eksploratif (*Exploratory Data Analysis*).  
2. Menganalisis atribut-atribut yang paling berkontribusi dalam memprediksi keputusan nasabah berlangganan deposito berjangka melalui ekstraksi aturan pohon keputusan (*decision rules*) dan peringkat *feature importance*.  
3. Membangun dan membandingkan kinerja model prediksi **Decision Tree** dan **Random Forest** menggunakan metrik *Accuracy, Precision, Recall, F1-score,* dan *Confusion Matrix* pada skenario tanpa dan dengan atribut duration.

## **1.6 Manfaat Penelitian**

* **Manfaat Teoritis (Akademis):** Memberikan rujukan metodologis dalam penelitian Data Mining mengenai pengaruh penghapusan variabel pasca-interaksi (duration) terhadap pergeseran *feature importance* dan struktur pohon keputusan, serta membuktikan efektivitas kombinasi algoritma tunggal (*Decision Tree*) dan *ensemble* (*Random Forest*) pada data perbankan yang tidak seimbang.  
* **Manfaat Praktis (Operasional Perbankan):** Menyediakan daftar aturan keputusan (*if-then rules*) dan kriteria prioritas nasabah yang dapat langsung digunakan oleh tim telemarketing bank untuk menyaring daftar calon nasabah potensial sebelum panggilan telepon dilakukan, sehingga meningkatkan rasio konversi dan menghemat biaya kampanye.

---

# **BAB II: STUDI LITERATUR DAN KEBARUAN PENELITIAN**

## **2.1 Telaah Penelitian Terdahulu**

Sebagai fondasi dasar, penelitian ini merujuk pada studi orisinal pembuat dataset, yaitu [Moro, Cortez, dan Rita (2014)](https://doi.org/10.1016/j.dss.2014.03.001) dalam jurnal *Decision Support Systems* berjudul *"A data-driven approach to predict the success of bank telemarketing"*, yang menginisiasi pemanfaatan teknik penambangan data untuk memprediksi keberhasilan pemasaran deposito berjangka.  
Berikut adalah kajian terhadap penelitian terdahulu yang relevan :

1. **Aurelia dan Hiryanto (2025)** — *"Sistem Rekomendasi Deposito Berjangka Menggunakan Metode Random Forest: Studi Kasus pada Bank Marketing UCI"* (*Computatio: Journal of Computer Science and Information Systems*, Vol. 9, No. 1, hlm. 1–8). Penelitian ini menerapkan algoritma **Random Forest** dengan variasi parameter jumlah fitur (*mtry*) serta menghitung *Variable Importance Measure (VIM)* pada dataset UCI Bank Marketing. Hasil penelitian menunjukkan bahwa tiga atribut yang paling berhubungan dengan keputusan nasabah adalah duration, age, dan balance.  
2. **Chen (2024)** — *"Subscribing prediction of term deposit based on decision tree, random forest and support vector machine"* (*Applied and Computational Engineering*, Vol. 54, hlm. 150–156). Penelitian ini membandingkan **Decision Tree**, **Random Forest**, dan **Support Vector Machine (SVM)** dengan menguji pengaruh kedalaman pohon (*max\_depth* 1 sampai 6\) terhadap akurasi dan *feature importance*. Hasilnya menunjukkan urutan *feature importance* yang konsisten antara Decision Tree dan Random Forest, dengan duration sebagai atribut tertinggi dan default sebagai atribut terendah.  
3. **Zaki, Khodadadi, Lim, dan Towfek (2024)** — *"Predictive Analytics and Machine Learning in Direct Marketing for Anticipating Bank Term Deposit Subscriptions"* (*American Journal of Business and Operations Research*, Vol. 11, No. 1, hlm. 79–88). Penelitian ini melakukan analisis *crosstabulation* pada variabel kategorikal nasabah dan membandingkan algoritma **Random Forest**, Gaussian Naive Bayes, serta K-Nearest Neighbor (KNN). Random Forest terbukti mengungguli Naive Bayes dan KNN dengan capaian *Accuracy* 87,50%, *Precision* 87,83%, dan *Negative Predictive Value* 93,00%.  
4. **Olajide, Andrew, dan Wreford (2023)** — *"Bank Term Deposit Service Patronage Forecasting Using Machine Learning"* (*Vallis Aurea*, Vol. 9, No. 2, hlm. 53–64). Penelitian ini mengkombinasikan seleksi fitur berbasis *Information Gain* dan penanganan ketimpangan kelas untuk membandingkan **Random Forest** dan XGBoost pada dataset UCI Bank Marketing, yang menghasilkan *Accuracy* 95%, *Recall* 92%, dan *F1-score* 94%.  
5. **Safarkhani dan Moro (2021)** — *"Improving the Accuracy of Predicting Bank Depositor's Behavior Using a Decision Tree"* (*Applied Sciences*, Vol. 11, No. 19, 9016). Penelitian yang melibatkan penulis asli dataset ini mengembangkan model prediksi perilaku deposan menggunakan **Decision Tree (J48)** dengan seleksi fitur dan membandingkannya terhadap Logistic Regression serta Naive Bayes. Decision Tree J48 meraih kinerja tertinggi dengan *Accuracy* 94,39%, *Sensitivity (Recall)* 97,5%, dan *Specificity* 70,9%.

## **2.2 Identifikasi Keterbatasan dan Celah Penelitian (*Research Gap*)**

Berdasarkan telaah kritis terhadap kelima studi terdahulu di atas, ditemukan tiga celah penelitian (*research gap*) yang nyata:

1. **Masih Disertakannya Variabel Pasca-Interaksi (duration) pada Analisis Faktor Utama:** Studi terbaru seperti Aurelia & Hiryanto (2025) dan Chen (2024) masih memasukkan duration ke dalam pemodelan utama. Akibatnya, skor *feature importance* selalu didominasi secara ekstrem oleh durasi panggilan telepon, sementara kontribusi atribut profil nasabah yang tersedia sebelum panggilan dilakukan (seperti hasil kampanye masa lalu, kondisi saldo, kepemilikan kredit rumah, dan pekerjaan) menjadi bias atau tertutup.  
2. **Pemisahan antara Ekstraksi Aturan Keputusan dan Uji Konsistensi *Ensemble*:** Penelitian Safarkhani & Moro (2021) hanya berfokus pada pohon keputusan tunggal (Decision Tree), sedangkan Aurelia & Hiryanto (2025) serta Zaki et al. (2024) hanya berfokus pada Random Forest. Belum banyak studi yang menyandingkan ekstraksi aturan *if-then* dari Decision Tree secara langsung dengan uji konsistensi *feature importance* dari Random Forest pada skenario tanpa duration.  
3. **Ketidaklengkapan Metrik Evaluasi pada Studi Perbandingan Pohon Keputusan:** Studi Chen (2024) yang membandingkan Decision Tree dan Random Forest hanya menggunakan metrik *Accuracy*, padahal rasio kelas positif pada dataset Bank Marketing hanya 11,7%. Tanpa *Precision, Recall,* dan *F1-score*, kemampuan model dalam mengenali nasabah yang benar-benar berlangganan deposito tidak dapat terukur secara valid.

## **2.3 Kontribusi yang Ditawarkan Penelitian**

Penelitian ini menawarkan tiga kontribusi spesifik dibandingkan penelitian sebelumnya:

1. **Isolasi Faktor Pra-Kampanye yang Realistis:** Menyajikan perbandingan terukur antara **Skenario 1 (Model Utama Tanpa duration)** dan **Skenario 2 (Model Pembanding Dengan duration)**, sehingga mampu membuktikan pergeseran urutan faktor penentu keputusan nasabah ketika variabel pasca-panggilan dikeluarkan.  
2. **Kombinasi Interpretabilitas Aturan dan Konsistensi Fitur:** Menghasilkan pohon aturan keputusan (*decision rules*) dari **Decision Tree** yang siap dipakai tim pemasaran bank, sekaligus memvalidasi apakah atribut pembentuk cabang utama pohon tersebut konsisten dengan peringkat *Gini Importance* pada **Random Forest**.  
3. **Evaluasi Objektif Berbasis Penanganan Ketimpangan Kelas:** Menerapkan pembagian data *stratified split* (80:20), pembobotan kelas (class\_weight='balanced'), dan evaluasi lima komponen (*Confusion Matrix, Accuracy, Precision, Recall, F1-score*) untuk memastikan model memiliki sensitivitas (*Recall*) yang tinggi terhadap nasabah kelas minoritas (yes).

---

# **BAB III: PERANCANGAN DATASET DAN ATRIBUT PENELITIAN**

## **3.1 Sumber, Cara Memperoleh, dan Jumlah Dataset**

* **Sumber Dataset:** Dataset diperoleh secara terbuka dan resmi dari repositori ilmiah internasional **UCI Machine Learning Repository** dengan nama **Bank Marketing Dataset** melalui tautan [https\://archive.ics.uci.edu/dataset/222/bank+marketing](https://archive.ics.uci.edu/dataset/222/bank+marketing) yang dikurasi oleh Moro, Rita, dan Cortez (2012).  
* **Cara Memperoleh:** Mengunduh berkas arsip bank.zip dari laman repositori UCI dan memilih varian berkas lengkap bernama **bank-full.csv** yang berformat *Comma-Separated Values* dengan pemisah titik koma (;).  
* **Jumlah Data:** Dataset memiliki total **45.211 baris data (instans/observasi)** dan **17 kolom** yang terdiri atas **16 atribut input (fitur prediktor)** dan **1 atribut target (y)**, yang diurutkan berdasarkan waktu dari Mei 2008 hingga November 2010\.

## **3.2 Penjelasan Lengkap Atribut Penelitian**

Seluruh 16 atribut input dan 1 atribut target dikelompokkan ke dalam lima kategori fungsional dengan rincian sebagai berikut:

| No | Kelompok | Nama Atribut | Deskripsi |
| :---: | :---- | :---- | :---- |
| 1 | Demografi | age | Usia nasabah dalam satuan tahun (rentang 18 hingga 95 tahun) |
| 2 | Demografi | job | Jenis pekerjaan nasabah (admin., blue-collar, entrepreneur, housemaid, management, retired, self-employed, services, student, technician, unemployed, unknown) |
| 3 | Demografi | marital | Status pernikahan nasabah (divorced \[cerai/janda/duda\], married, single) |
| 4 | Demografi | education | Tingkat pendidikan terakhir nasabah (primary, secondary, tertiary, unknown) |
| 5 | Kondisi Keuangan | default | Apakah nasabah memiliki riwayat kredit macet? (no, yes) |
| 6 | Kondisi Keuangan | balance | Rata-rata saldo tahunan nasabah dalam mata uang Euro (€) |
| 7 | Kondisi Keuangan | housing | Apakah nasabah memiliki pinjaman kredit pemilikan rumah / KPR? (no, yes) |
| 8 | Kondisi Keuangan | loan | Apakah nasabah memiliki pinjaman pribadi (*personal loan*) yang sedang berjalan? (no, yes) |
| 9 | Kontak Pemasaran | contact | Jenis saluran komunikasi yang digunakan saat menghubungi nasabah (cellular, telephone, unknown) |
| 10 | Kontak Pemasaran | day | Tanggal kontak terakhir dalam bulan berjalan (1 hingga 31\) |
| 11 | Kontak Pemasaran | month | Bulan kontak terakhir dalam setahun (jan, feb, mar, ..., nov, dec) |
| 12 | Kontak Pemasaran | duration | Durasi kontak panggilan terakhir dalam satuan detik (*dikeluarkan pada Skenario 1, disertakan pada Skenario 2*) |
| 13 | Riwayat Kampanye | campaign | Jumlah kontak telepon yang dilakukan kepada nasabah selama kampanye berjalan (termasuk kontak terakhir) |
| 14 | Riwayat Kampanye | pdays | Jumlah hari yang berlalu sejak nasabah terakhir dihubungi pada kampanye sebelumnya (nilai \-1 berarti belum pernah dihubungi) |
| 15 | Riwayat Kampanye | previous | Jumlah kontak yang dilakukan kepada nasabah sebelum kampanye ini berlangsung |
| 16 | Riwayat Kampanye | poutcome | Hasil dari kampanye pemasaran sebelumnya (failure, other, success, unknown) |
| **17** | **Keluaran** | **y (Biner)** | **Apakah nasabah memutuskan berlangganan deposito berjangka?**  |

## **3.3 Variabel Target (Pendekatan *Supervised Learning*)**

Penelitian ini menggunakan pendekatan *supervised learning* (klasifikasi biner) dengan variabel target **y**. Kelas positif didefinisikan sebagai **y \= yes (bernilai 1\)** yaitu nasabah yang setuju berlangganan deposito berjangka, sedangkan kelas negatif didefinisikan sebagai **y \= no (bernilai 0\)** yaitu nasabah yang menolak berlangganan deposito berjangka.

## **3.4 Alasan Pemilihan Atribut dan Relevansinya terhadap Permasalahan**

1. **Relevansi Kelompok Demografi (age, job, marital, education):** Tahap siklus hidup, stabilitas pekerjaan, dan tingkat literasi keuangan nasabah sangat berkaitan dengan preferensi instrumen investasi berisiko rendah seperti deposito berjangka (misalnya nasabah pensiunan atau manajemen dengan dana mengendap).  
2. **Relevansi Kelompok Kondisi Keuangan (default, balance, housing, loan):** Kemampuan finansial nasabah untuk menyisihkan dana ke dalam deposito berjangka berhubungan langsung dengan ketersediaan saldo rata-rata tahunan (balance) serta ada atau tidaknya beban cicilan KPR (housing) maupun pinjaman pribadi (loan).  
3. **Relevansi Kelompok Kontak dan Riwayat Kampanye (contact, day, month, campaign, pdays, previous, poutcome):** Respons nasabah terhadap penawaran telemarketing sangat dipengaruhi oleh waktu penawaran (musim/bulan tertentu) dan pengalaman masa lalu nasabah (poutcome \= success menunjukkan loyalitas atau kepercayaan terhadap produk bank).  
4. **Alasan Eksklusi Atribut duration pada Model Utama:** Meskipun duration tersedia di dalam dataset, durasi panggilan baru terbentuk setelah agen berbicara dengan nasabah. Jika tujuan bank adalah menentukan *siapa nasabah yang harus dihubungi terlebih dahulu*, maka atribut duration tidak relevan secara operasional pra-kampanye dan harus dikeluarkan dari Model Utama (Skenario 1\) agar tidak menimbulkan kebocoran informasi masa depan (*target leakage* praktis).

## **3.5 Strategi Penanganan Data Kosong, Data Duplikat, Data Tidak Konsisten, dan Atribut Kategorikal**

Untuk menjamin kualitas data sebelum masuk ke tahap pemodelan, ditetapkan strategi *preprocessing* yang terukur:

1. **Strategi Penanganan Data Kosong (*Missing Values* dan Label "unknown"):**  
   Secara teknis dalam berkas bank-full.csv, tidak terdapat sel kosong (NULL atau NaN), tetapi ketiadaan informasi direpresentasikan dengan teks **"unknown"** pada empat atribut kategorikal: job (288 baris / 0,64%), education (1.857 baris / 4,11%), contact (13.020 baris / 28,80%), dan poutcome (36.959 baris / 81,75%). Jika baris yang memuat "unknown" dihapus (*listwise deletion*), maka lebih dari 80% data akan hilang. Oleh karena itu, nilai "unknown" **dipertahankan sebagai kategori tersendiri (*explicit category*)** karena status belum tercatatnya informasi kontak atau riwayat kampanye memiliki makna prediktif tersendiri bagi pohon keputusan.  
2. **Strategi Penanganan Data Duplikat (*Duplicate Records*):**  
   Dilakukan pemeriksaan duplikasi baris identik pada seluruh 17 kolom menggunakan fungsi pengecekan duplikat (drop\_duplicates). Apabila ditemukan baris yang 100% identik pada seluruh atribut input dan target (terutama pada skenario 15 atribut setelah duration dihapus), maka baris duplikat akibat kesalahan pencatatan teknis akan dibersihkan pada tahap audit data, dengan tetap memverifikasi apakah kesamaan profil tersebut murni kebetulan antar-individu atau duplikasi pencatatan sistem.  
3. **Strategi Penanganan Data Tidak Konsisten dan Nilai Khusus (*Inconsistent Data & Special Values*):**  
   1. **Nilai \-1 pada Atribut pdays:** Nilai \-1 bukan merupakan kesalahan input atau anomali negatif yang tidak valid, melainkan kode khusus yang menandakan nasabah belum pernah dihubungi sebelumnya (selaras dengan nilai previous \= 0). Konsistensi silang antara pdays \= \-1 dan previous \= 0 akan diverifikasi. Selain itu, dibuat atribut penanda tambahan atau dibiarkan pada pohon keputusan karena algoritma pohon mampu memisahkan ambang batas pdays \<= \-1 secara eksak.  
   2. **Nilai Negatif pada Atribut balance:** Saldo tahunan negatif merepresentasikan nasabah yang mengalami *overdraft* (saldo minus/hutang rekening), sehingga nilainya sah secara perbankan dan tidak dihapus.  
   3. **Konsistensi Tipe Data dan *Outlier*:** Seluruh tipe data numerik dipastikan bertipe *integer* dan string kategorikal dibersihkan dari spasi berlebih (*whitespace trimming*). Algoritma Decision Tree dan Random Forest bersifat tahan (*robust*) terhadap *outlier* numerik karena pemisahan simpul didasarkan pada urutan proporsi sampel, bukan jarak Euclidean.  
4. **Strategi Penanganan Atribut Kategorikal (*Categorical Encoding*):**  
   1. **Label Encoding (Biner 0/1):** Diterapkan pada atribut kategorikal dua kelas yaitu default, housing, loan, dan target y (no \= 0, yes \= 1).  
   2. **One-Hot Encoding:** Diterapkan pada atribut kategorikal multikelas nominal (job, marital, education, contact, month, poutcome) untuk mengubah setiap kategori menjadi kolom biner terpisah (0 atau 1), sehingga algoritma tidak mengasumsikan urutan tingkatan semu antar-kategori pekerjaan atau bulan.

---

# **BAB IV: PERANCANGAN METODE DATA MINING**

## **4.1 Konsep Dasar Algoritma yang Dipilih dan Alasan Kesesuaiannya**

Penelitian ini menerapkan dua algoritma klasifikasi berbasis pohon keputusan:

1. **Decision Tree (Pohon Keputusan — Algoritma Utama):**  
   1. **Konsep Dasar:** Decision Tree membangun model klasifikasi berbentuk struktur pohon secara *top-down* (memecah data dari simpul akar / *root node* menuju simpul daun / *leaf node*). Pemilihan atribut pemisah terbaik pada setiap simpul didasarkan pada ukuran kemurnian kelas, yaitu **Gini Impurity** (mengukur probabilitas kesalahan klasifikasi acak pada simpul) atau **Information Gain / Entropy** (mengukur penurunan tingkat ketidakpastian informasi setelah pemisahan).  
   2. **Alasan Kesesuaian:** Sangat sesuai dengan tujuan penelitian karena mampu menghasilkan aturan keputusan eksplisit berbentuk logika *JIKA-MAKA (if-then rules)* yang memetakan interaksi antar-faktor nasabah (contoh: hubungan kombinasi hasil kampanye masa lalu, kepemilikan KPR, dan saldo terhadap keputusan deposito).  
2. **Random Forest (Hutan Acak — Algoritma Pembanding):**  
   1. **Konsep Dasar:** Random Forest merupakan metode *ensemble learning* berbasis *bagging (bootstrap aggregating)* yang melatih ratusan pohon keputusan secara paralel menggunakan sampel data acak (*bootstrap sample*) dan subset fitur acak pada setiap pemisahan simpul. Prediksi akhir ditentukan melalui pemungutan suara terbanyak (*majority voting*), sedangkan tingkat kepentingan atribut (*feature importance*) dihitung dari rata-rata pengurangan ketidakmurnian Gini (*Mean Decrease in Impurity*) di seluruh pohon.  
   2. **Alasan Kesesuaian:** Sangat sesuai sebagai pembanding untuk mengatasi kelemahan Decision Tree tunggal yang rentan mengalami perubahan struktur akibat fluktuasi data (*high variance / overfitting*), sekaligus memberikan peringkat kuantitatif faktor-faktor yang paling berhubungan dengan keputusan nasabah.

## **4.2 Tahapan Penelitian Secara Menyeluruh**

Tahapan metodologi penelitian dirancang secara berurutan dari hulu ke hilir:

1. **Pengumpulan Data (*Data Collection*):** Mengakuisisi dataset bank-full.csv (45.211 baris, 17 atribut) dari UCI Machine Learning Repository.  
2. **Prapemrosesan Data (*Data Preprocessing*):** Melakukan audit kualitas data (pemeriksaan nilai "unknown", duplikasi, konsistensi pdays dan previous), melakukan transformasi *Label Encoding* dan *One-Hot Encoding*, memisahkan fitur untuk Skenario 1 (tanpa duration) dan Skenario 2 (dengan duration), serta membagi data secara *stratified*.  
3. **Eksplorasi Data (*Exploratory Data Analysis / EDA*):** Melakukan analisis statistik deskriptif, visualisasi rasio ketimpangan kelas target (yes vs no), serta tabulasi silang (*crosstabulation*) dan distribusi *boxplot/histogram* antara masing-masing kelompok atribut terhadap keputusan berlangganan deposito.  
4. **Pemodelan Data Mining (*Modeling*):** Melatih model **Decision Tree** dan **Random Forest** pada *data training* dengan penerapan pembobotan kelas (class\_weight='balanced') dan pengaturan parameter (*hyperparameter tuning* terarah).  
5. **Evaluasi dan Analisis Faktor (*Evaluation & Factor Interpretation*):** Menguji model pada *data testing* menggunakan *Confusion Matrix, Accuracy, Precision, Recall,* dan *F1-score*, memvisualisasikan pohon aturan keputusan, serta membandingkan konsistensi *feature importance* antara kedua algoritma dan kedua skenario.

## **4.3 Persiapan Dataset untuk Pemodelan dan Penentuan Parameter**

1. **Pembagian Data (*Stratified Train-Test Split*):**  
   Dataset dibagi dengan rasio **80% Data Training (36.168 baris)** dan **20% Data Testing (9.043 baris)** menggunakan teknik **Stratified Random Sampling** (stratify \= y, random\_state \= 42). Teknik *stratified* wajib digunakan agar proporsi nasabah yang berlangganan deposito (11,7% yes dan 88,3% no) terjaga persis sama di dalam himpunan pelatihan maupun pengujian.  
2. **Tanpa Normalisasi Skala Numerik:**  
   Atribut numerik (age, balance, day, campaign, pdays, previous) tidak dikenakan *Min-Max Scaling* atau *Z-Score Standardization* karena algoritma berbasis pohon memotong data berdasarkan nilai ambang batas ordinal (*threshold split*), sehingga skala asli dipertahankan agar aturan keputusan tetap mudah dibaca dalam satuan aslinya (misalnya saldo dalam satuan Euro dan usia dalam tahun).  
3. **Penentuan Parameter Model (*Hyperparameter Configuration*):**  
   1. **Parameter Decision Tree:** Menguji kriteria pemisahan criterion \= \['gini', 'entropy'\], kedalaman maksimum pohon max\_depth \= \[4, 5, 6, 8\] (dibatasi agar pohon aturan tidak terlalu rimbun/overfitting dan mudah diinterpretasikan), min\_samples\_leaf \= 50, serta class\_weight \= 'balanced'.  
   2. **Parameter Random Forest:** Menggunakan jumlah pohon n\_estimators \= \[100, 200\], kriteria criterion \= 'gini', jumlah fitur maksimum per cabang max\_features \= 'sqrt', max\_depth \= \[10, 15, None\], serta class\_weight \= 'balanced'.

## **4.4 Alasan Pemilihan Metode Dibandingkan Alternatif Algoritma Lain**

Sesuai dengan prinsip pembandingan karakteristik algoritma klasifikasi berdasarkan **kompleksitas, akurasi, dan interpretabilitas model**, berikut adalah alasan ilmiah pemilihan Decision Tree dan Random Forest dibandingkan metode alternatif lain (seperti KNN, Naive Bayes, Logistic Regression, dan SVM):

| Algoritma Klasifikasi | Kompleksitas Komputasi & Pra Pemrosesan | Akurasi & Penanganan Hubungan Non-Linier | Interpretabilitas untuk Analisis Faktor | Alasan Pemilihan / Penolakan dalam Penelitian Ini |
| :---- | :---- | :---- | :---- | :---- |
| **Decision Tree (Utama)** | Rendah–Sedang; tidak butuh normalisasi skala; tahan terhadap *outlier* | Baik; mampu menangkap interaksi non-linier antar-fitur campuran | **Sangat Tinggi (*White-box*)**; menghasilkan aturan *if-then* visual | **Dipilih** karena menjawab langsung kebutuhan ekstraksi pola karakteristik nasabah yang mudah dipahami manajemen bank |
| **Random Forest (Pembanding)** | Sedang; pelatihan paralel *ensemble* beberapa pohon | **Sangat Tinggi & Stabil**; tahan *overfitting* pada data berdimensi campuran | **Sedang–Tinggi**; menyediakan skor kuantitatif *feature importance* | **Dipilih** sebagai pembanding akurasi sekaligus penguji konsistensi urutan faktor terpenting |
| **K-Nearest Neighbor / KNN (Alternatif)** | **Kompleksitas Waktu Uji Sangat Tinggi** pada 45.211 baris; wajib normalisasi skala | Sensitif terhadap *outlier*, skala fitur, dan pembengkakan dimensi *One-Hot Encoding* | **Sangat Rendah (*Black-box*)**; tidak menghasilkan aturan atau peringkat faktor | **Tidak dipilih** karena lambat pada dataset 45 ribu baris dan tidak mampu menjelaskan faktor penentu keputusan nasabah |
| **Naive Bayes (Alternatif)** | Sangat Rendah dan cepat | Kurang optimal karena mengasumsikan semua atribut saling bebas (*independensi fitur*) | Sedang (berbasis probabilitas bersyarat tiap fitur secara terpisah) | **Tidak dipilih** karena pada data perbankan terdapat korelasi kuat antar-fitur (misalnya antara pdays, previous, dan poutcome) yang melanggar asumsi Naive Bayes |
| **Support Vector Machine / SVM (Alternatif)** | **Sangat Tinggi** (O(n²) hingga O(n³)) pada 45.211 baris data | Tinggi, tetapi sensitif terhadap skala fitur dan ketimpangan kelas | **Rendah** (terutama pada kernel non-linier / RBF) | **Tidak dipilih** karena biaya komputasi sangat berat pada 45.211 sampel dan sulit diinterpretasikan menjadi aturan bisnis |

# 

# **BAB V: RANCANGAN EKSPERIMEN DAN EVALUASI**

## **5.1 Skenario Eksperimen**

Eksperimen dirancang ke dalam dua skenario utama (berdasarkan perlakuan atribut duration) dan dua algoritma, menghasilkan empat matriks pengujian inti ditambah pengujian variasi parameter:

| No | Deskripsi | Algoritma | Tujuan |
| :---- | :---- | :---- | :---- |
| 1A | **Model Utama 15 Atribut Tanpa duration** | Decision Tree (max\_depth \= 4, 5, 6; gini vs entropy; class\_weight='balanced') | Mengekstraksi pohon aturan keputusan (*decision rules*) murni dari profil nasabah pra-kampanye dan mengukur metrik klasifikasi |
| 1B | **Model Utama 15 Atribut Tanpa duration** | Random Forest (n\_estimators \= 100, 200; class\_weight='balanced') | Mengekstraksi peringkat *feature importance* murni karakteristik nasabah dan membandingkan peningkatan performa terhadap Decision Tree |
| 2A | **Model Pembanding 16 Atribut Dengan duration** | Decision Tree (max\_depth \= 4, 5, 6; class\_weight='balanced') | Mengamati perubahan struktur simpul akar (*root node*) dan cabang pohon keputusan ketika durasi panggilan disertakan |
| 2B | **Model Pembanding 16 Atribut Dengan duration** | Random Forest (n\_estimators \= 100, 200; class\_weight='balanced') | Membuktikan secara empiris seberapa besar variabel duration mendominasi dan menggeser skor *feature importance* atribut lainnya |

## 

## **5.2 Metrik Evaluasi dan Alasan Pemilihannya**

Seluruh eksperimen diuji pada *data testing* (9.043 baris) menggunakan lima instrumen evaluasi:

1. **Confusion Matrix:** Memetakan tabulasi silang antara kelas aktual dan kelas prediksi yang mencakup *True Positive (TP)*, *True Negative (TN)*, *False Positive (FP)*, dan *False Negative (FN)*. **Alasan pemilihan:** Memberikan visibilitas langsung terhadap jumlah nasabah potensial yang berhasil ditemukan (TP) maupun yang terlewatkan oleh model (FN).  
2. **Accuracy:** Mengukur rasio total prediksi benar (TP \+ TN) / Total Data. **Alasan pemilihan:** Digunakan sebagai indikator kinerja dasar secara keseluruhan, namun tidak dijadikan satu-satunya patokan karena adanya ketimpangan kelas (88,3% kelas no).  
3. **Precision:** Mengukur rasio ketepatan prediksi positif TP / (TP \+ FP). **Alasan pemilihan:** Penting untuk mengukur efisiensi biaya telemarketing—semakin tinggi *Precision*, semakin sedikit waktu agen yang terbuang untuk menelepon nasabah yang ternyata menolak.  
4. **Recall (Sensitivity):** Mengukur proporsi nasabah aktual berlangganan yang berhasil terdeteksi oleh model TP / (TP \+ FN). **Alasan pemilihan:** Sangat krusial bagi bank agar tidak kehilangan calon deposan potensial (*meminimalkan False Negative*).  
5. **F1-score:** Rata-rata harmonis dari *Precision* dan *Recall* (2 \* (Precision \* Recall) / (Precision \+ Recall)). **Alasan pemilihan:** Merupakan metrik utama paling objektif untuk menilai keberhasilan model pada dataset dengan distribusi kelas tidak seimbang (*imbalanced dataset*).

## **5.3 Pemanfaatan Hasil Eksperimen untuk Menjawab Rumusan Masalah**

Hasil dari tahapan eksperimen dipetakan secara langsung untuk menjawab ketiga rumusan masalah penelitian:

* **Menjawab Rumusan Masalah 1 (Karakteristik Nasabah):** Dijawab melalui hasil *Exploratory Data Analysis (EDA)* berupa grafik perbandingan distribusi dan tabel proporsi silang (*crosstabulation*) yang merinci profil demografi, rata-rata saldo, beban pinjaman, dan riwayat kontak antara kelompok nasabah y \= yes dan y \= no.  
* **Menjawab Rumusan Masalah 2 (Faktor/Atribut yang Berhubungan Paling Kuat):** Dijawab melalui penyandingan top-5 atribut pada simpul teratas pohon **Decision Tree** (Eksperimen 1A) dengan top-5 skor *Gini Feature Importance* pada **Random Forest** (Eksperimen 1B), serta membandingkan pergeserannya terhadap Eksperimen 2A dan 2B. Atribut yang konsisten berada di peringkat teratas pada kedua model ditetapkan sebagai faktor utama yang berhubungan dengan keputusan nasabah.  
* **Menjawab Rumusan Masalah 3 (Penerapan dan Perbandingan Algoritma Klasifikasi):** Dijawab melalui tabel komparasi metrik evaluasi (*Accuracy, Precision, Recall, F1-score*) antara Decision Tree dan Random Forest beserta kumpulan aturan keputusan (*if-then rules*) yang diekstraksi dari model pohon terbaik.

## **5.4 Luaran yang Diharapkan dan Indikator Keberhasilan Penelitian**

* **Hasil / Luaran yang Diharapkan:**  
  * Profil deskriptif karakteristik nasabah yang berlangganan deposito berjangka.  
  * Daftar peringkat tingkat kepentingan atribut (*feature importance ranking*) pra-kampanye (tanpa duration) vs pasca-kampanye (dengan duration).  
  * Sekumpulan aturan keputusan eksplisit (*if-then decision rules*) dari Decision Tree yang dapat dioperasionalkan oleh tim pemasaran bank.  
  * Tabel evaluasi komparatif performa algoritma Decision Tree dan Random Forest.  
* **Ukuran Keberhasilan Penelitian:**  
  * **Keberhasilan Kuantitatif:** Model mampu melampaui kinerja tebakan naif pada kelas minoritas dengan mencapai nilai **Recall kelas positif (yes) minimal di atas 60%–70%** pada skenario realistis tanpa duration (dan di atas 80% pada skenario dengan duration) serta menghasilkan nilai **F1-score** yang seimbang melalui penerapan *stratified split* dan *class weighting*.  
  * **Keberhasilan Kualitatif / Analitis:** Teridentifikasinya minimal 3 hingga 5 faktor utama yang konsisten antara cabang teratas Decision Tree dan peringkat *feature importance* Random Forest, serta terbentuknya aturan keputusan dengan kedalaman maksimal 4–6 level yang bebas dari *overfitting* (selisih performa antara *data training* dan *data testing* kurang dari 5%).

---

# **BAB VI: RENCANA PELAKSANAAN PENELITIAN**

## **6.1 Target Capaian dan Luaran Penelitian**

Target capaian dari pelaksanaan penelitian ini meliputi empat luaran terukur:

1. **Dokumen Proposal Penelitian Data Mining:** Dokumen rancangan penelitian sistematis sebagai luaran Ujian Tengah Semester (UTS).  
2. **Kode Sumber Eksperimen (*Executable Notebook*):** Skrip pemrograman Python pada *Google Collaboratory* (*Jupyter Notebook*) yang memuat tahapan *preprocessing*, EDA, pemodelan *Scikit-Learn* (Decision Tree dan Random Forest), hingga visualisasi evaluasi yang dapat direproduksi (*reproducible*).  
3. **Model Klasifikasi dan Aturan Keputusan Pemasaran:** Model terlatih beserta ekstraksi aturan *if-then* penargetan nasabah deposito berjangka.  
4. **Laporan Akhir Penelitian / Artikel Ilmiah:** Laporan hasil eksperimen komprehensif pada akhir semester (UAS).

## **6.2 Jadwal Kegiatan Penelitian**

Pelaksanaan penelitian dirancang selama 14 minggu perkuliahan dalam satu semester. Berikut adalah rincian tahapan kegiatan pelaksanaan penelitian:  
**Tabel 6.1 Rincian Jadwal Kegiatan Penelitian**

| Minggu Ke- | Tahapan Kegiatan Penelitian | Rincian Aktivitas |
| :---- | :---- | :---- |
| Minggu 1–2 | K1. Identifikasi Masalah & Pemilihan Dataset | Menentukan topik pemasaran perbankan, mengunduh dataset UCI Bank Marketing, dan merumuskan masalah |
| Minggu 3–4 | K2. Studi Literatur & Perumusan *Research Gap* | Mengkaji paper dasar Moro et al. (2014) dan 5 jurnal terbaru (2021–2025) serta memetakan celah penelitian |
| Minggu 5–6 | K3. Perancangan Metodologi & Proposal UTS | Merancang skema *preprocessing*, skenario atribut duration, konfigurasi algoritma, dan finalisasi dokumen proposal |
| Minggu 7–8 | K4. Akuisisi Data, Audit Kualitas & *Preprocessing* | Menjalankan pemeriksaan kategori "unknown", duplikasi, konsistensi pdays, *Encoding*, dan *Stratified Split* 80:20 di Python |
| Minggu 9 | K5. *Exploratory Data Analysis (EDA)* | Membuat visualisasi distribusi kelas target, *crosstabulation* kategori pekerjaan/pendidikan/kampanye, dan *boxplot* saldo/usia |
| Minggu 10–11 | K6. Eksperimen Pemodelan Skenario 1 & Skenario 2 | Melatih model Decision Tree dan Random Forest beserta variasi parameter (max\_depth, criterion, n\_estimators) |
| Minggu 12 | K7. Evaluasi Model & Analisis *Feature Importance* | Menghitung *Confusion Matrix, Accuracy, Precision, Recall, F1-score*, visualisasi pohon, dan ekstraksi *feature importance* |
| Minggu 13–14 | K8. Penyusunan Laporan Akhir & Presentasi Hasil | Menyusun pembahasan komprehensif, kesimpulan, rekomendasi bisnis perbankan, dan presentasi akhir |

## **6.3 Pengorganisasian dan Pembagian Tugas Penelitian (Tugas Individu)**

Penelitian ini dikerjakan secara **individu (mandiri)**, sehingga seluruh rangkaian kegiatan mulai dari identifikasi masalah, pengolahan data, pemodelan algoritma, hingga penyusunan laporan akhir dilaksanakan sepenuhnya oleh peneliti tunggal. Agar beban kerja mandiri terkelola secara terstruktur sesuai tahapan metode Data Mining, peneliti membagi tanggung jawab pelaksanaan ke dalam empat peran fungsional sebagai berikut:

| Peran Fungsional Peneliti | Jadwal Terkait | Rincian Tanggung Jawab Teknis dan Akademis |
| :---- | :---- | :---- |
| **1\. Perumus Masalah & Penelaah Literatur** | Minggu 1–6 (Kegiatan K1–K3) | Merumuskan masalah dan tujuan penelitian, menelaah literatur 5 tahun terakhir (2021–2025), mengidentifikasi *research gap*, serta menyusun dokumen Proposal Penelitian UTS. |
| **2\. Pelaksana *Data Engineering* & EDA** | Minggu 7–9 (Kegiatan K4–K5) | Mengunduh dan memeriksa integritas dataset bank-full.csv, menangani kategori "unknown" dan nilai khusus pdays \= \-1, menerapkan *Label Encoding* dan *One-Hot Encoding*, membagi data secara *stratified* (80:20), serta memvisualisasikan karakteristik nasabah. |
| **3\. Pengembang Model *Data Mining*** | Minggu 10–11 (Kegiatan K6) | Mengimplementasikan algoritma **Decision Tree** dan **Random Forest** menggunakan pustaka *Scikit-Learn* di Python pada Skenario 1 (tanpa duration) dan Skenario 2 (dengan duration), serta melakukan pengaturan parameter (max\_depth, criterion, n\_estimators, class\_weight='balanced'). |
| **4\. Evaluator Model & Analis Keputusan Bisnis** | Minggu 12–14 (Kegiatan K7–K8) | Mengevaluasi kinerja model dengan *Confusion Matrix, Accuracy, Precision, Recall,* dan *F1-score*, mengekstraksi aturan keputusan (*if-then rules*) serta peringkat *feature importance*, dan menyusun rekomendasi strategi telemarketing pada laporan akhir. |

## 

## **6.4 Rencana Implementasi dan Pemanfaatan Hasil Penelitian**

Apabila model klasifikasi dan analisis faktor ini berhasil dibangun serta memenuhi indikator evaluasi, hasil penelitian akan dimanfaatkan melalui tiga skema implementasi praktis pada operasional perbankan:

1. **Penyaringan Daftar Panggilan Prioritas (*Lead Scoring & Call List Prioritization*):** Sebelum kampanye telemarketing dimulai, database nasabah bank dimasukkan ke dalam model Skenario 1 (tanpa duration). Nasabah yang diprediksi masuk ke dalam kelas positif (yes) dengan probabilitas tertinggi ditempatkan pada daftar prioritas utama untuk dihubungi oleh agen telemarketing.  
2. **Panduan Skrip dan Segmentasi Kampanye Berbasis Aturan (*Rule-Based Campaign Targeting*):** Aturan *if-then* yang diekstraksi dari **Decision Tree** (misalnya kombinasi nasabah dengan riwayat kampanye masa lalu sukses, tidak memiliki beban KPR, pada rentang saldo dan bulan tertentu) dijadikan pedoman standar operasional (SOP) bagi tim pemasaran untuk menyesuaikan penawaran suku bunga deposito yang relevan.  
3. **Optimalisasi Waktu dan Saluran Kontak:** Hasil analisis atribut kontak (month, day, contact) dimanfaatkan oleh manajemen kampanye untuk menjadwalkan panggilan telemarketing pada bulan-bulan dan saluran komunikasi (cellular) yang terbukti memiliki rasio konversi berlangganan paling tinggi, sehingga menekan biaya telepon operasional bank secara signifikan.

---

# **DAFTAR PUSTAKA**

1. Aurelia, V., & Hiryanto, L. (2025). Sistem Rekomendasi Deposito Berjangka Menggunakan Metode Random Forest: Studi Kasus pada Bank Marketing UCI. *Computatio: Journal of Computer Science and Information Systems*, 9(1), 1–8. [https\://doi.org/10.24912/computatio.v9i1.32667](https://doi.org/10.24912/computatio.v9i1.32667)  
2. Chen, Y. (2024). Subscribing prediction of term deposit based on decision tree, random forest and support vector machine. *Applied and Computational Engineering*, 54, 150–156. [https\://doi.org/10.54254/2755-2721/54/20241411](https://doi.org/10.54254/2755-2721/54/20241411)  
3. Moro, S., Cortez, P., & Rita, P. (2014). A data-driven approach to predict the success of bank telemarketing. *Decision Support Systems*, 62, 22–31. [https\://doi.org/10.1016/j.dss.2014.03.001](https://doi.org/10.1016/j.dss.2014.03.001)  
4. Moro, S., Rita, P., & Cortez, P. (2012). *Bank Marketing* \[Dataset\]. UCI Machine Learning Repository. [https\://archive.ics.uci.edu/dataset/222/bank+marketing](https://archive.ics.uci.edu/dataset/222/bank+marketing)  
5. Olajide, M. B., Andrew, A. O., & Wreford, S. O. (2023). Bank Term Deposit Service Patronage Forecasting Using Machine Learning. *Vallis Aurea*, 9(2), 53–64. [10.2507/IJVA.9.2.5.106](https://doi.org/10.2507/IJVA.9.2.5.106)  
6. Safarkhani, F., & Moro, S. (2021). Improving the Accuracy of Predicting Bank Depositor's Behavior Using a Decision Tree. *Applied Sciences*, 11(19), 9016\. [https\://doi.org/10.3390/app11199016](https://doi.org/10.3390/app11199016)  
7. Zaki, N. M., Khodadadi, N., Lim, W. H., & Towfek, S. K. (2024). Predictive Analytics and Machine Learning in Direct Marketing for Anticipating Bank Term Deposit Subscriptions. *American Journal of Business and Operations Research*, 11(1), 79–88. [10.54216/AJBOR.110110](https://doi.org/10.54216/AJBOR.110110)