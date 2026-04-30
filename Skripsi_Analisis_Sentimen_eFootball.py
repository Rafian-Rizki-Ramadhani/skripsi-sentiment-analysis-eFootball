# %% Cell 1
# !pip install -q google-play-scraper
# !pip install -q Sastrawi
# !pip install -q missingno
# !pip install -q wordcloud
# !pip install -q transformers==4.40.0 accelerate
# !pip install -q torch-geometric
# !pip install -q torch-scatter torch-sparse -f https://data.pyg.org/whl/torch-$(python -c "import torch; print(torch.__version__.split('+')[0])").html

# %% Cell 2
# !pip install -q google-play-scraper
# !pip install -q Sastrawi
# !pip install -q missingno
# !pip install -q wordcloud
# !pip install -q transformers==4.40.0 accelerate
# !pip install -q torch-geometric
# !pip install -q torch-scatter torch-sparse -f https://data.pyg.org/whl/torch-$(python -c "import torch; print(torch.__version__.split('+')[0])").html

# %% Cell 3
import pandas as pd
import numpy as np
from google_play_scraper import app, reviews_all, Sort
import json
import matplotlib.pyplot as plt
import seaborn as sns
sns.set_theme(style="darkgrid")
# from google.colab import files

# %% Cell 4
detail_efoot = app('jp.konami.pesam', lang='id', country='id')
print(detail_efoot)

# %% Cell 5
efoot_rev = reviews_all(
    'jp.konami.pesam',
    lang='id',
    country='id',
    sort=Sort.NEWEST
)

# %% Cell 6
df_efoot = pd.DataFrame(np.array(efoot_rev), columns=['review'])
df_efoot = df_efoot.join(pd.DataFrame(df_efoot.pop('review').tolist()))
df_efoot.head()

# %% Cell 7
df_efoot_filt = df_efoot[(df_efoot['at'] >= '2025-08-14') & (df_efoot['at'] < '2026-01-01')]
df_efoot_filt = df_efoot_filt.reset_index(drop=True)
df_efoot_filt

# %% Cell 8
df_efoot_fix = df_efoot_filt[['content', 'score']]
df_efoot_fix.columns = ['review', 'rating']
df_efoot_fix

# %% Cell 9
fig, ax = plt.subplots(figsize=(10,6))
sns.countplot(x=df_efoot_fix["rating"])
ax.bar_label(ax.containers[0])
plt.title("Perbandingan Jumlah Tiap Skor Penilaian")
plt.xlabel("Skor Penilaian")
plt.ylabel("Jumlah")

# %% Cell 10
df = df_efoot_fix[df_efoot_fix.rating!=3]
df = df.reset_index(drop=True)
df

# %% Cell 11
# df_preclean = df.copy()
# df_preclean.to_csv('df_preclean.csv')
# files.download('df_preclean.csv')

# %% Cell 12
df_efoot_fix = pd.read_csv('/Users/rafianrizkiramadhani/Documents/UGM/Statistika/Skripsi/df_preclean.csv')

# %% Cell 13
# Distribusi skor penilaian
fig, ax = plt.subplots(figsize=(10, 6))
sns.countplot(x=df_efoot_fix["rating"], ax=ax)
ax.bar_label(ax.containers[0])
plt.title("Perbandingan Jumlah Tiap Skor Penilaian")
plt.xlabel("Skor Penilaian")
plt.ylabel("Jumlah")
plt.show()

# %% Cell 14
df = df_efoot_fix[df_efoot_fix.rating != 3]
df = df.reset_index(drop=True)
df

# %% Cell 15
def label_sentiment(row):
    if row == 1:
        result = 'Negatif'
    elif row == 2:
        result = 'Negatif'
    else:
        result = 'Positif'
    return result

df['rating'] = df['rating'].apply(label_sentiment)
df

# %% Cell 16
df = df_efoot_fix.drop('Unnamed: 0', axis=1)
df

# %% Cell 17
df.groupby('rating').count()

# %% Cell 18
from matplotlib import colors as mcolors
rating_df = df.groupby('rating').count()['review'].reset_index().sort_values(by='review', ascending=False)

percent_rating = rating_df.review
labels = rating_df.rating
colors = ['royalblue', 'crimson']
my_pie, _, _ = plt.pie(percent_rating, radius=2, labels=labels, colors=colors, autopct='%1.1f%%')
plt.setp(my_pie, width=0.8, edgecolor='white')
plt.show()

# %% Cell 19
import missingno as msno

# Missing value sebelum preprocessing
msno.bar(df, color='crimson')
plt.show()

# %% Cell 20
print("Jumlah duplikat:", df.duplicated().sum())

# %% Cell 21
df = df.drop_duplicates()
df = df.reset_index(drop=True)
print("Shape setelah hapus duplikat:", df.shape)
df.groupby('rating').count()['review']

# %% Cell 22
rating_df = df.groupby('rating').count()['review'].reset_index().sort_values(by='review', ascending=False)
percent_rating = rating_df.review
labels = rating_df.rating
colors = ['royalblue', 'crimson']
my_pie, _, _ = plt.pie(percent_rating, radius=2, labels=labels, colors=colors, autopct='%1.1f%%')
plt.setp(my_pie, width=0.8, edgecolor='white')
plt.show()

# %% Cell 23
review_len_neg = df[df['rating'] == "Negatif"]['review'].str.split().map(lambda x: len(x))
review_len_pos = df[df['rating'] == "Positif"]['review'].str.split().map(lambda x: len(x))

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
ax1.hist(review_len_neg, color='crimson')
ax1.set_title('Ulasan Negatif')
ax2.hist(review_len_pos, color='royalblue')
ax2.set_title('Ulasan Positif')
fig.suptitle('Histogram Persebaran Jumlah Kata dalam Ulasan (Sebelum Preprocessing)')
plt.show()

# %% Cell 24
review_charlen_neg = df[df['rating'] == "Negatif"]['review'].str.len()
review_charlen_pos = df[df['rating'] == "Positif"]['review'].str.len()

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
ax1.hist(review_charlen_neg, color='crimson')
ax1.set_title('Ulasan Negatif')
ax2.hist(review_charlen_pos, color='royalblue')
ax2.set_title('Ulasan Positif')
fig.suptitle('Histogram Persebaran Jumlah Karakter dalam Ulasan (Sebelum Preprocessing)')
plt.show()

# %% Cell 25
import re
import nltk
from nltk.corpus import stopwords
from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory

# %% Cell 26
# df_preclean = df.copy()
# # df_preclean.to_csv('df_preclean.csv')
# # files.download('df_preclean.csv')

# %% Cell 27
df = df.reset_index(drop=True)

# %% Cell 28
def clean_text(text):
    if not isinstance(text, str):
        return ""
    
    text = text.lower()
    
    # Hapus URL
    text = re.sub(r'((www\.[^\s]+)|(https?://[^\s]+))', '', text)
    
    # Hapus mention
    text = re.sub(r'@[\s]+', '', text)
    
    # Hapus hashtag tetapi tetap simpan teksnya
    text = re.sub(r'#([^\s]+)', r'\1', text)
    
    # Hapus tanda baca kecuali spasi
    text = re.sub(r'[^\w\s]', ' ', text)
    
    # Hapus angka dan karakter tanda hubung
    text = re.sub(r'[\d-]', '', text)
    
    # Hapus spasi berlebih
    text = re.sub(r'(\w)\1{2,}', r'\1\1', text)
    
    return text

df['review'] = df['review'].apply(clean_text)

# %% Cell 29
def remove_emojis(text):
    emoji_pattern = re.compile("[" 
                  u"\U0001F600-\U0001F64F"
                  u"\U0001F300-\U0001F5FF"
                  u"\U0001F680-\U0001F6FF"
                  u"\U0001F700-\U0001F77F"
                  u"\U0001F780-\U0001F7FF"
                  u"\U0001F800-\U0001F8FF"
                  u"\U0001F900-\U0001F9FF"
                  u"\U0001FA00-\U0001FA6F"
                  u"\U0001FA70-\U0001FAFF"
                  u"\U0001F1E0-\U0001F1FF"
                  u"\U00002702-\U000027B0"
                  u"\U000024C2-\U0001F251"
                  "]+", flags=re.UNICODE)
    return emoji_pattern.sub(r'', text)

df['review'] = df['review'].astype(str).apply(remove_emojis)

# %% Cell 30
normal_id = pd.read_csv('/Users/rafianrizkiramadhani/Documents/UGM/Statistika/Skripsi/Kamus Normalisasi/Normalisasi Fix.csv',
                        encoding='latin-1', delimiter=',')
normal_id = normal_id.rename(columns={'ï»¿Tidak Formal': 'Tidak Formal'})
normal_id

# %% Cell 31
informal = normal_id['Tidak Formal'].values.tolist()
formal   = normal_id['Formal'].values.tolist()

def formalize_text(text, formal, informal):
    text = text.split(" ")
    for i in range(len(text)):
        if text[i] in informal:
            ind = informal.index(text[i])
            text[i] = formal[ind]
    return " ".join(text)

df['review'] = df['review'].apply(lambda x: formalize_text(x, formal, informal))

# %% Cell 32
slangwords = {"@": "di", "abis": "habis", "ad": "ada", "adlh": "adalah", "afaik": "as far as i know", "ahaha": "haha", "aj": "saja", "ajep-ajep": "dunia gemerlap", "ak": "saya", "akika": "aku", "akkoh": "aku", "akuwh": "aku", "alay": "norak", "alow": "halo", "ambilin": "ambilkan", "ancur": "hancur", "anjrit": "anjing", "anter": "antar", "ap2": "apa-apa", "apasih": "apa sih", "apes": "sial", "aps": "apa", "aq": "saya", "aquwh": "aku", "asbun": "asal bunyi", "aseekk": "asyik", "asekk": "asyik", "asem": "asam", "aspal": "asli tetapi palsu", "astul": "asal tulis", "ato": "atau", "au ah": "tidak mau tahu", "awak": "saya", "ay": "sayang", "ayank": "sayang", "b4": "sebelum", "bakalan": "akan", "bandes": "bantuan desa", "bangedh": "banget", "banpol": "bantuan polisi", "banpur": "bantuan tempur", "basbang": "basi", "bcanda": "bercanda", "bdg": "bandung", "begajulan": "nakal", "beliin": "belikan", "bencong": "banci", "bentar": "sebentar", "ber3": "bertiga", "beresin": "membereskan", "bete": "bosan", "beud": "banget", "bg": "abang", "bgmn": "bagaimana", "bgt": "banget", "bijimane": "bagaimana", "bintal": "bimbingan mental", "bkl": "akan", "bknnya": "bukannya", "blegug": "bodoh", "blh": "boleh", "bln": "bulan", "blum": "belum", "bnci": "benci", "bnran": "yang benar", "bodor": "lucu", "bokap": "ayah", "boker": "buang air besar", "bokis": "bohong", "boljug": "boleh juga", "bonek": "bocah nekat", "boyeh": "boleh", "br": "baru", "brg": "bareng", "bro": "saudara laki-laki", "bru": "baru", "bs": "bisa", "bsen": "bosan", "bt": "buat", "btw": "ngomong-ngomong", "buaya": "tidak setia", "bubbu": "tidur", "bubu": "tidur", "bumil": "ibu hamil", "bw": "bawa", "bwt": "buat", "byk": "banyak", "byrin": "bayarkan", "cabal": "sabar", "cadas": "keren", "calo": "makelar", "can": "belum", "capcus": "pergi", "caper": "cari perhatian", "ce": "cewek", "cekal": "cegah tangkal", "cemen": "penakut", "cengengesan": "tertawa", "cepet": "cepat", "cew": "cewek", "chuyunk": "sayang", "cimeng": "ganja", "cipika cipiki": "cium pipi kanan cium pipi kiri", "ciyh": "sih", "ckepp": "cakep", "ckp": "cakep", "cmiiw": "correct me if i'm wrong", "cmpur": "campur", "cong": "banci", "conlok": "cinta lokasi", "cowwyy": "maaf", "cp": "siapa", "cpe": "capek", "cppe": "capek", "cucok": "cocok", "cuex": "cuek", "cumi": "Cuma miscall", "cups": "culun", "curanmor": "pencurian kendaraan bermotor", "curcol": "curahan hati colongan", "cwek": "cewek", "cyin": "cinta", "d": "di", "dah": "deh", "dapet": "dapat", "de": "adik", "dek": "adik", "demen": "suka", "deyh": "deh", "dgn": "dengan", "diancurin": "dihancurkan", "dimaafin": "dimaafkan", "dimintak": "diminta", "disono": "di sana", "dket": "dekat", "dkk": "dan kawan-kawan", "dll": "dan lain-lain", "dlu": "dulu", "dngn": "dengan", "dodol": "bodoh", "doku": "uang", "dongs": "dong", "dpt": "dapat", "dri": "dari", "drmn": "darimana", "drtd": "dari tadi", "dst": "dan seterusnya", "dtg": "datang", "duh": "aduh", "duren": "durian", "ed": "edisi", "egp": "emang gue pikirin", "eke": "aku", "elu": "kamu", "emangnya": "memangnya", "emng": "memang", "endak": "tidak", "enggak": "tidak", "envy": "iri", "ex": "mantan", "fax": "facsimile", "fifo": "first in first out", "folbek": "follow back", "fyi": "sebagai informasi", "gaada": "tidak ada uang", "gag": "tidak", "gaje": "tidak jelas", "gak papa": "tidak apa-apa", "gan": "juragan", "gaptek": "gagap teknologi", "gatek": "gagap teknologi", "gawe": "kerja", "gbs": "tidak bisa", "gebetan": "orang yang disuka", "geje": "tidak jelas", "gepeng": "gelandangan dan pengemis", "ghiy": "lagi", "gile": "gila", "gimana": "bagaimana", "gino": "gigi nongol", "githu": "gitu", "gj": "tidak jelas", "gmana": "bagaimana", "gn": "begini", "goblok": "bodoh", "golput": "golongan putih", "gowes": "mengayuh sepeda", "gpny": "tidak punya", "gr": "gede rasa", "gretongan": "gratisan", "gtau": "tidak tahu", "gua": "saya", "guoblok": "goblok", "gw": "saya", "ha": "tertawa", "haha": "tertawa", "hallow": "halo", "hankam": "pertahanan dan keamanan", "hehe": "he", "helo": "halo", "hey": "hai", "hlm": "halaman", "hny": "hanya", "hoax": "isu bohong", "hr": "hari", "hrus": "harus", "hubdar": "perhubungan darat", "huff": "mengeluh", "hum": "rumah", "humz": "rumah", "ilang": "hilang", "ilfil": "tidak suka", "imho": "in my humble opinion", "imoetz": "imut", "item": "hitam", "itungan": "hitungan", "iye": "iya", "ja": "saja", "jadiin": "jadi", "jaim": "jaga image", "jayus": "tidak lucu", "jdi": "jadi", "jem": "jam", "jga": "juga", "jgnkan": "jangankan", "jir": "anjing", "jln": "jalan", "jomblo": "tidak punya pacar", "jubir": "juru bicara", "jutek": "galak", "k": "ke", "kab": "kabupaten", "kabor": "kabur", "kacrut": "kacau", "kadiv": "kepala divisi", "kagak": "tidak", "kalo": "kalau", "kampret": "sialan", "kamtibmas": "keamanan dan ketertiban masyarakat", "kamuwh": "kamu", "kanwil": "kantor wilayah", "karna": "karena", "kasubbag": "kepala subbagian", "katrok": "kampungan", "kayanya": "kayaknya", "kbr": "kabar", "kdu": "harus", "kec": "kecamatan", "kejurnas": "kejuaraan nasional", "kekeuh": "keras kepala", "kel": "kelurahan", "kemaren": "kemarin", "kepengen": "mau", "kepingin": "mau", "kepsek": "kepala sekolah", "kesbang": "kesatuan bangsa", "kesra": "kesejahteraan rakyat", "ketrima": "diterima", "kgiatan": "kegiatan", "kibul": "bohong", "kimpoi": "kawin", "kl": "kalau", "klianz": "kalian", "kloter": "kelompok terbang", "klw": "kalau", "km": "kamu", "kmps": "kampus", "kmrn": "kemarin", "knal": "kenal", "knp": "kenapa", "kodya": "kota madya", "komdis": "komisi disiplin", "komsov": "komunis sovyet", "kongkow": "kumpul bareng teman-teman", "kopdar": "kopi darat", "korup": "korupsi", "kpn": "kapan", "krenz": "keren", "krm": "kirim", "kt": "kita", "ktmu": "ketemu", "ktr": "kantor", "kuper": "kurang pergaulan", "kw": "imitasi", "kyk": "seperti", "la": "lah", "lam": "salam", "lamp": "lampiran", "lanud": "landasan udara", "latgab": "latihan gabungan", "lebay": "berlebihan", "leh": "boleh", "lelet": "lambat", "lemot": "lambat", "lgi": "lagi", "lgsg": "langsung", "liat": "lihat", "litbang": "penelitian dan pengembangan", "lmyn": "lumayan", "lo": "kamu", "loe": "kamu", "lola": "lambat berfikir", "louph": "cinta", "low": "kalau", "lp": "lupa", "luber": "langsung, umum, bebas, dan rahasia", "luchuw": "lucu", "lum": "belum", "luthu": "lucu", "lwn": "lawan", "maacih": "terima kasih", "mabal": "bolos", "macem": "macam", "macih": "masih", "maem": "makan", "magabut": "makan gaji buta", "maho": "homo", "mak jang": "kaget", "maksain": "memaksa", "malem": "malam", "mam": "makan", "maneh": "kamu", "maniez": "manis", "mao": "mau", "masukin": "masukkan", "melu": "ikut", "mepet": "dekat sekali", "mgu": "minggu", "migas": "minyak dan gas bumi", "mikol": "minuman beralkohol", "miras": "minuman keras", "mlah": "malah", "mngkn": "mungkin", "mo": "mau", "mokad": "mati", "moso": "masa", "mpe": "sampai", "msk": "masuk", "mslh": "masalah", "mt": "makan teman", "mubes": "musyawarah besar", "mulu": "melulu", "mumpung": "selagi", "munas": "musyawarah nasional", "muntaber": "muntah dan berak", "musti": "mesti", "muupz": "maaf", "mw": "now watching", "n": "dan", "nanam": "menanam", "nanya": "bertanya", "napa": "kenapa", "napi": "narapidana", "napza": "narkotika, alkohol, psikotropika, dan zat adiktif", "narkoba": "narkotika, psikotropika, dan obat terlarang", "nasgor": "nasi goreng", "nda": "tidak", "ndiri": "sendiri", "ne": "ini", "nekolin": "neokolonialisme", "nembak": "menyatakan cinta", "ngabuburit": "menunggu berbuka puasa", "ngaku": "mengaku", "ngambil": "mengambil", "nganggur": "tidak punya pekerjaan", "ngapah": "kenapa", "ngaret": "terlambat", "ngasih": "memberikan", "ngebandel": "berbuat bandel", "ngegosip": "bergosip", "ngeklaim": "mengklaim", "ngeksis": "menjadi eksis", "ngeles": "berkilah", "ngelidur": "menggigau", "ngerampok": "merampok", "ngga": "tidak", "ngibul": "berbohong", "ngiler": "mau", "ngiri": "iri", "ngisiin": "mengisikan", "ngmng": "bicara", "ngomong": "bicara", "ngubek2": "mencari-cari", "ngurus": "mengurus", "nie": "ini", "nih": "ini", "niyh": "nih", "nmr": "nomor", "nntn": "nonton", "nobar": "nonton bareng", "np": "now playing", "ntar": "nanti", "ntn": "nonton", "numpuk": "bertumpuk", "nutupin": "menutupi", "nyari": "mencari", "nyekar": "menyekar", "nyicil": "mencicil", "nyoblos": "mencoblos", "nyokap": "ibu", "ogah": "tidak mau", "ol": "online", "ongkir": "ongkos kirim", "oot": "out of topic", "org2": "orang-orang", "ortu": "orang tua", "otda": "otonomi daerah", "otw": "on the way, sedang di jalan", "pacal": "pacar", "pake": "pakai", "pala": "kepala", "pansus": "panitia khusus", "parpol": "partai politik", "pasutri": "pasangan suami istri", "pd": "pada", "pede": "percaya diri", "pelatnas": "pemusatan latihan nasional", "pemda": "pemerintah daerah", "pemkot": "pemerintah kota", "pemred": "pemimpin redaksi", "penjas": "pendidikan jasmani", "perda": "peraturan daerah", "perhatiin": "perhatikan", "pesenan": "pesanan", "pgang": "pegang", "pi": "tapi", "pilkada": "pemilihan kepala daerah", "pisan": "sangat", "pk": "penjahat kelamin", "plg": "paling", "pmrnth": "pemerintah", "polantas": "polisi lalu lintas", "ponpes": "pondok pesantren", "pp": "pulang pergi", "prg": "pergi", "prnh": "pernah", "psen": "pesan", "pst": "pasti", "pswt": "pesawat", "pw": "posisi nyaman", "qmu": "kamu", "rakor": "rapat koordinasi", "ranmor": "kendaraan bermotor", "re": "reply", "ref": "referensi", "rehab": "rehabilitasi", "rempong": "sulit", "repp": "balas", "restik": "reserse narkotika", "rhs": "rahasia", "rmh": "rumah", "ru": "baru", "ruko": "rumah toko", "rusunawa": "rumah susun sewa", "ruz": "terus", "saia": "saya", "salting": "salah tingkah", "sampe": "sampai", "samsek": "sama sekali", "sapose": "siapa", "satpam": "satuan pengamanan", "sbb": "sebagai berikut", "sbh": "sebuah", "sbnrny": "sebenarnya", "scr": "secara", "sdgkn": "sedangkan", "sdkt": "sedikit", "se7": "setuju", "sebelas dua belas": "mirip", "sembako": "sembilan bahan pokok", "sempet": "sempat", "sendratari": "seni drama tari", "sgt": "sangat", "shg": "sehingga", "siech": "sih", "sikon": "situasi dan kondisi", "sinetron": "sinema elektronik", "siramin": "siramkan", "sj": "saja", "skalian": "sekalian", "sklh": "sekolah", "skt": "sakit", "slesai": "selesai", "sll": "selalu", "slma": "selama", "slsai": "selesai", "smpt": "sempat", "smw": "semua", "sndiri": "sendiri", "soljum": "sholat jumat", "songong": "sombong", "sory": "maaf", "sosek": "sosial-ekonomi", "sotoy": "sok tahu", "spa": "siapa", "sppa": "siapa", "spt": "seperti", "srtfkt": "sertifikat", "stiap": "setiap", "stlh": "setelah", "suk": "masuk", "sumpek": "sempit", "syg": "sayang", "t4": "tempat", "tajir": "kaya", "tau": "tahu", "taw": "tahu", "td": "tadi", "tdk": "tidak", "teh": "kakak perempuan", "telat": "terlambat", "telmi": "telat berpikir", "temen": "teman", "tengil": "menyebalkan", "tepar": "terkapar", "tggu": "tunggu", "tgu": "tunggu", "thankz": "terima kasih", "thn": "tahun", "tilang": "bukti pelanggaran", "tipiwan": "TvOne", "tks": "terima kasih", "tlp": "telepon", "tls": "tulis", "tmbah": "tambah", "tmen2": "teman-teman", "tmpah": "tumpah", "tmpt": "tempat", "tngu": "tunggu", "tnyta": "ternyata", "tokai": "tai", "toserba": "toko serba ada", "tpi": "tapi", "trdhulu": "terdahulu", "trima": "terima kasih", "trm": "terima", "trs": "terus", "trutama": "terutama", "ts": "penulis", "tst": "tahu sama tahu", "ttg": "tentang", "tuch": "tuh", "tuir": "tua", "tw": "tahu", "u": "kamu", "ud": "sudah", "udah": "sudah", "ujg": "ujung", "ul": "ulangan", "unyu": "lucu", "uplot": "unggah", "urang": "saya", "usah": "perlu", "utk": "untuk", "valas": "valuta asing", "w/": "dengan", "wadir": "wakil direktur", "wamil": "wajib militer", "warkop": "warung kopi", "warteg": "warung tegal", "wat": "buat", "wkt": "waktu", "wtf": "what the fuck", "xixixi": "tertawa", "ya": "iya", "yap": "iya", "yaudah": "ya sudah", "yawdah": "ya sudah", "yg": "yang", "yl": "yang lain", "yo": "iya", "yowes": "ya sudah", "yup": "iya", "7an": "tujuan", "ababil": "abg labil", "acc": "accord", "adlah": "adalah", "adoh": "aduh", "aha": "tertawa", "aing": "saya", "aja": "saja", "ajj": "saja", "aka": "dikenal juga sebagai", "akko": "aku", "akku": "aku", "akyu": "aku", "aljasa": "asal jadi saja", "ama": "sama", "ambl": "ambil", "anjir": "anjing", "ank": "anak", "ap": "apa", "apaan": "apa", "ape": "apa", "aplot": "unggah", "apva": "apa", "aqu": "aku", "asap": "sesegera mungkin", "aseek": "asyik", "asek": "asyik", "aseknya": "asyiknya", "asoy": "asyik", "astrojim": "astagfirullahaladzim", "ath": "kalau begitu", "atuh": "kalau begitu", "ava": "avatar", "aws": "awas", "ayang": "sayang", "ayok": "ayo", "bacot": "banyak bicara", "bales": "balas", "bangdes": "pembangunan desa", "bangkotan": "tua", "banpres": "bantuan presiden", "bansarkas": "bantuan sarana kesehatan", "bazis": "badan amal, zakat, infak, dan sedekah", "bcoz": "karena", "beb": "sayang", "bejibun": "banyak", "belom": "belum", "bener": "benar", "ber2": "berdua", "berdikari": "berdiri di atas kaki sendiri", "bet": "banget", "beti": "beda tipis", "beut": "banget", "bgd": "banget", "bgs": "bagus", "bhubu": "tidur", "bimbuluh": "bimbingan dan penyuluhan", "bisi": "kalau-kalau", "bkn": "bukan", "bl": "beli", "blg": "bilang", "blm": "belum", "bls": "balas", "bnchi": "benci", "bngung": "bingung", "bnyk": "banyak", "bohay": "badan aduhai", "bokep": "porno", "bokin": "pacar", "bole": "boleh", "bolot": "bodoh", "bonyok": "ayah ibu", "bpk": "bapak", "brb": "segera kembali", "brngkt": "berangkat", "brp": "berapa", "brur": "saudara laki-laki", "bsa": "bisa", "bsk": "besok", "bu_bu": "tidur", "bubarin": "bubarkan", "buber": "buka bersama", "bujubune": "luar biasa", "buser": "buru sergap", "bwhn": "bawahan", "byar": "bayar", "byr": "bayar", "c8": "chat", "cabut": "pergi", "caem": "cakep", "cama-cama": "sama-sama", "cangcut": "celana dalam", "cape": "capek", "caur": "jelek", "cekak": "tidak ada uang", "cekidot": "coba lihat", "cemplungin": "cemplungkan", "ceper": "pendek", "ceu": "kakak perempuan", "cewe": "cewek", "cibuk": "sibuk", "cin": "cinta", "ciye": "cie", "ckck": "ck", "clbk": "cinta lama bersemi kembali", "cmpr": "campur", "cnenk": "senang", "congor": "mulut", "cow": "cowok", "coz": "karena", "cpa": "siapa", "gokil": "gila", "gombal": "suka merayu", "gpl": "tidak pakai lama", "gpp": "tidak apa-apa", "gretong": "gratis", "gt": "begitu", "gtw": "tidak tahu", "gue": "saya", "guys": "teman-teman", "gws": "cepat sembuh", "haghaghag": "tertawa", "hakhak": "tertawa", "handak": "bahan peledak", "hansip": "pertahanan sipil", "hellow": "halo", "helow": "halo", "hi": "hai", "hlng": "hilang", "hnya": "hanya", "houm": "rumah", "hrs": "harus", "hubad": "hubungan angkatan darat", "hubla": "perhubungan laut", "huft": "mengeluh", "humas": "hubungan masyarakat", "idk": "saya tidak tahu", "ilfeel": "tidak suka", "imba": "jago sekali", "imoet": "imut", "info": "informasi", "itung": "hitung", "isengin": "bercanda", "iyala": "iya lah", "iyo": "iya", "jablay": "jarang dibelai", "jadul": "jaman dulu", "jancuk": "anjing", "jd": "jadi", "jdikan": "jadikan", "jg": "juga", "jgn": "jangan", "jijay": "jijik", "jkt": "jakarta", "jnj": "janji", "jth": "jatuh", "jurdil": "jujur adil", "jwb": "jawab", "ka": "kakak", "kabag": "kepala bagian", "kacian": "kasihan", "kadit": "kepala direktorat", "kaga": "tidak", "kaka": "kakak", "kamtib": "keamanan dan ketertiban", "kamuh": "kamu", "kamyu": "kamu", "kapt": "kapten", "kasat": "kepala satuan", "kasubbid": "kepala subbidang", "kau": "kamu", "kbar": "kabar", "kcian": "kasihan", "keburu": "terlanjur", "kedubes": "kedutaan besar", "kek": "seperti", "keknya": "kayaknya", "keliatan": "kelihatan", "keneh": "masih", "kepikiran": "terpikirkan", "kepo": "mau tahu urusan orang", "kere": "tidak punya uang", "kesian": "kasihan", "ketauan": "ketahuan", "keukeuh": "keras kepala", "khan": "kan", "kibus": "kaki busuk", "kk": "kakak", "klian": "kalian", "klo": "kalau", "kluarga": "keluarga", "klwrga": "keluarga", "kmari": "kemari", "kmpus": "kampus", "kn": "kan", "knl": "kenal", "knpa": "kenapa", "kog": "kok", "kompi": "komputer", "komtiong": "komunis Tiongkok", "konjen": "konsulat jenderal", "koq": "kok", "kpd": "kepada", "kptsan": "keputusan", "krik": "garing", "krn": "karena", "ktauan": "ketahuan", "ktny": "katanya", "kudu": "harus", "kuq": "kok", "ky": "seperti", "kykny": "kayanya", "laka": "kecelakaan", "lambreta": "lambat", "lansia": "lanjut usia", "lapas": "lembaga pemasyarakatan", "lbur": "libur", "lekong": "laki-laki", "lg": "lagi", "lgkp": "lengkap", "lht": "lihat", "linmas": "perlindungan masyarakat", "lmyan": "lumayan", "lngkp": "lengkap", "loch": "loh", "lol": "tertawa", "lom": "belum", "loupz": "cinta", "lowh": "kamu", "lu": "kamu", "luchu": "lucu", "luff": "cinta", "luph": "cinta", "lw": "kamu", "lwt": "lewat", "maaciw": "terima kasih", "mabes": "markas besar", "macem-macem": "macam-macam", "madesu": "masa depan suram", "maen": "main", "mahatma": "maju sehat bersama", "mak": "ibu", "makasih": "terima kasih", "malah": "bahkan", "malu2in": "memalukan", "mamz": "makan", "manies": "manis", "mantep": "mantap", "markus": "makelar kasus", "mba": "mbak", "mending": "lebih baik", "mgkn": "mungkin", "mhn": "mohon", "miker": "minuman keras", "milis": "mailing list", "mksd": "maksud", "mls": "malas", "mnt": "minta", "moge": "motor gede", "mokat": "mati", "mosok": "masa", "msh": "masih", "mskpn": "meskipun", "msng2": "masing-masing", "muahal": "mahal", "muker": "musyawarah kerja", "mumet": "pusing", "muna": "munafik", "munaslub": "musyawarah nasional luar biasa", "musda": "musyawarah daerah", "muup": "maaf", "muuv": "maaf", "nal": "kenal", "nangis": "menangis", "naon": "apa", "napol": "narapidana politik", "naq": "anak", "narsis": "bangga pada diri sendiri", "nax": "anak", "ndak": "tidak", "ndut": "gendut", "nekolim": "neokolonialisme", "nelfon": "menelepon", "ngabis2in": "menghabiskan", "ngakak": "tertawa", "ngambek": "marah", "ngampus": "pergi ke kampus", "ngantri": "mengantri", "ngapain": "sedang apa", "ngaruh": "berpengaruh", "ngawur": "berbicara sembarangan", "ngeceng": "kumpul bareng-bareng", "ngeh": "sadar", "ngekos": "tinggal di kos", "ngelamar": "melamar", "ngeliat": "melihat", "ngemeng": "bicara terus-terusan", "ngerti": "mengerti", "nggak": "tidak", "ngikut": "ikut", "nginep": "menginap", "ngisi": "mengisi", "ngmg": "bicara", "ngocol": "lucu", "ngomongin": "membicarakan", "ngumpul": "berkumpul", "ni": "ini", "nyasar": "tersesat", "nyariin": "mencari", "nyiapin": "mempersiapkan", "nyiram": "menyiram", "nyok": "ayo", "o/": "oleh", "ok": "ok", "priksa": "periksa", "pro": "profesional", "psn": "pesan", "psti": "pasti", "puanas": "panas", "qmo": "kamu", "qt": "kita", "rame": "ramai", "raskin": "rakyat miskin", "red": "redaksi", "reg": "register", "rejeki": "rezeki", "renstra": "rencana strategis", "reskrim": "reserse kriminal", "sni": "sini", "somse": "sombong sekali", "sorry": "maaf", "sosbud": "sosial-budaya", "sospol": "sosial-politik", "sowry": "maaf", "spd": "sepeda", "sprti": "seperti", "spy": "supaya", "stelah": "setelah", "subbag": "subbagian", "sumbangin": "sumbangkan", "sy": "saya", "syp": "siapa", "tabanas": "tabungan pembangunan nasional", "tar": "nanti", "taun": "tahun", "tawh": "tahu", "tdi": "tadi", "te2p": "tetap", "tekor": "rugi", "telkom": "telekomunikasi", "telp": "telepon", "temen2": "teman-teman", "tengok": "menjenguk", "terbitin": "terbitkan", "tgl": "tanggal", "thanks": "terima kasih", "thd": "terhadap", "thx": "terima kasih", "tipi": "TV", "tkg": "tukang", "tll": "terlalu", "tlpn": "telepon", "tman": "teman", "tmbh": "tambah", "tmn2": "teman-teman", "tmph": "tumpah", "tnda": "tanda", "tnh": "tanah", "togel": "toto gelap", "tp": "tapi", "tq": "terima kasih", "trgntg": "tergantung", "trims": "terima kasih", "cb": "coba", "y": "ya", "munfik": "munafik", "reklamuk": "reklamasi", "sma": "sama", "tren": "trend", "ngehe": "kesal", "mz": "mas", "analisise": "analisis", "sadaar": "sadar", "sept": "september", "nmenarik": "menarik", "zonk": "bodoh", "rights": "benar", "simiskin": "miskin", "ngumpet": "sembunyi", "hardcore": "keras", "akhirx": "akhirnya", "solve": "solusi", "watuk": "batuk", "ngebully": "intimidasi", "masy": "masyarakat", "still": "masih", "tauk": "tahu", "mbual": "bual", "tioghoa": "tionghoa", "faktakta": "fakta", "sohib": "teman", "rubahnn": "rubah", "trlalu": "terlalu", "nyela": "cela", "heters": "pembenci", "nyembah": "sembah", "most": "paling", "ikon": "lambang", "light": "terang", "pndukung": "pendukung", "setting": "atur", "seting": "akting", "next": "lanjut", "waspadalah": "waspada", "gantengsaya": "ganteng", "parte": "partai", "nyerang": "serang", "nipu": "tipu", "ktipu": "tipu", "jentelmen": "berani", "buangbuang": "buang", "tsangka": "tersangka", "kurng": "kurang", "ista": "nista", "less": "kurang", "koar": "teriak", "paranoid": "takut", "problem": "masalah", "tahi": "kotoran", "tirani": "tiran", "tilep": "tilap", "happy": "bahagia", "tak": "tidak", "penertiban": "tertib", "uasai": "kuasa", "mnolak": "tolak", "trending": "trend", "taik": "tahi", "wkwkkw": "tertawa", "ahokncc": "ahok", "istaa": "nista", "benarjujur": "jujur", "mgkin": "mungkin"}

# %% Cell 33
def fix_slangwords(text):
    sorted_keys = sorted(slangwords.keys(), key=lambda k: len(k.split()), reverse=True)
    for key in sorted_keys:
        pattern = r'\b' + re.escape(key) + r'\b'
        text = re.sub(pattern, slangwords[key], text, flags=re.IGNORECASE)
    return text

df['review'] = df['review'].apply(fix_slangwords)

# %% Cell 34
nltk.download('stopwords')

NEGATION_WORDS = {
    'tidak', 'bukan', 'tak', 'gak', 'ga', 'nggak', 'enggak', 'jangan', 'belum',
    'kurang', 'tanpa'
}

INTENSIFIER = {
    'sangat', 'banget', 'sekali', 'terlalu', 'cukup', 'agak', 'lumayan',
    'amat', 'paling', 'makin', 'iya'
}

CONTRAST = {
    'tapi', 'tetapi', 'namun', 'walau', 'meskipun', 'padahal'
}

SENTIMENT_IMPORTANT = NEGATION_WORDS | INTENSIFIER | CONTRAST

# %% Cell 35
from pathlib import Path

DATA_SEARCH_DIRS = [
    Path.cwd(),
    Path.cwd() / "data",
    Path.cwd() / "dataset",
]

def resolve_data_path(filename, required=True):
    candidates = [base / filename for base in DATA_SEARCH_DIRS]
    for path in candidates:
        if path.exists():
            return path
    if required:
        searched = "; ".join(str(p) for p in candidates)
        raise FileNotFoundError(
            f"File '{filename}' tidak ditemukan. Cari pada lokasi berikut: {searched}"
        )
    return None

stop_id = set(stopwords.words("indonesian"))
stop_en = set(stopwords.words("english"))
stop_all = stop_id.union(stop_en)

factory = StopWordRemoverFactory()
stop_sastrawi_id = set(factory.get_stop_words())
stop_all = stop_all.union(stop_sastrawi_id)

extra_stop_path = resolve_data_path("tala-stopwords-indonesia.txt", required=False)
if extra_stop_path is not None:
    extra_stop_id = pd.read_csv(extra_stop_path, header=None)[0].astype(str).tolist()
    stop_all = stop_all.union(extra_stop_id)
else:
    print("tala-stopwords-indonesia.txt tidak ditemukan; dipakai stopword bawaan NLTK + Sastrawi.")

stop_safe = stop_all - SENTIMENT_IMPORTANT

# %% Cell 36
def remove_stopwords_safe(text):
    return " ".join([word for word in str(text).split() if word not in stop_safe])

def remove_stopwords_all(text):
    return " ".join([word for word in str(text).split() if word not in stop_all])

def remove_space(text):
    return re.sub(r"\s+", " ", text).strip()

# df_model: stop words safe (untuk pemodelan, negasi dipertahankan)
df_model = df.copy()
df_model['review'] = df_model['review'].apply(lambda x: remove_stopwords_safe(x))
df_model['review'] = df_model['review'].apply(lambda x: remove_space(x))

# df: stop words all (untuk visualisasi)
df['review'] = df['review'].apply(lambda x: remove_stopwords_all(x))
df['review'] = df['review'].apply(lambda x: remove_space(x))

# %% Cell 37
factory = StemmerFactory()
stemmer = factory.create_stemmer()

def stemming(text):
    return stemmer.stem(text)

df['review'] = df['review'].apply(stemming)
df_model['review'] = df_model['review'].apply(stemming)

# %% Cell 38
df['review'] = df['review'].astype(str)
df = df.reset_index(drop=True)
df = df.replace(r'^\s*$', np.nan, regex=True)
df = df.dropna()

# %% Cell 39
msno.bar(df, color='crimson')
plt.show()

# %% Cell 40
print("Duplikat sesudah preprocessing:", df.duplicated().sum())
df = df.drop_duplicates()
df = df.reset_index(drop=True)
print("Shape akhir df:", df.shape)

# %% Cell 41
def remove_nya(text):
    if isinstance(text, str):
        text = re.sub(r'\b(\w+)nya\b', r'\1', text)
        text = re.sub(r'\bnya\b', '', text)
    return text

df['review'] = df['review'].apply(remove_nya)
df_model['review'] = df_model['review'].apply(remove_nya)

# %% Cell 42
df_model['review'] = df_model['review'].astype(str)
df_model = df_model.reset_index(drop=True)
df_model = df_model.replace(r'^\s*$', np.nan, regex=True)
df_model = df_model.dropna()
df_model = df_model.drop_duplicates()
df_model = df_model.reset_index(drop=True)
print("Shape df_model:", df_model.shape)
print(df_model['rating'].value_counts())

# df_model.to_csv('df_postclean.csv', index=False)
# files.download('df_postclean.csv')

# %% Cell 43
review = df['review']
word_counts = [len(doc.split()) for doc in review]
print("Statistik Jumlah Kata (Sesudah Preprocessing):")
print(pd.Series(word_counts).describe())

# %% Cell 44
review_len_neg = df[df['rating'] == "Negatif"]['review'].str.split().map(lambda x: len(x))
review_len_pos = df[df['rating'] == "Positif"]['review'].str.split().map(lambda x: len(x))

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
ax1.hist(review_len_neg, color='crimson')
ax1.set_title('Ulasan Negatif')
ax2.hist(review_len_pos, color='royalblue')
ax2.set_title('Ulasan Positif')
fig.suptitle('Histogram Persebaran Jumlah Kata dalam Ulasan (Sesudah Preprocessing)')
plt.show()

# %% Cell 45
review_charlen_neg = df[df['rating'] == "Negatif"]['review'].str.len()
review_charlen_pos = df[df['rating'] == "Positif"]['review'].str.len()

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
ax1.hist(review_charlen_neg, color='crimson')
ax1.set_title('Ulasan Negatif')
ax2.hist(review_charlen_pos, color='royalblue')
ax2.set_title('Ulasan Positif')
fig.suptitle('Histogram Persebaran Jumlah Karakter dalam Ulasan (Sesudah Preprocessing)')
plt.show()

# %% Cell 46
df_vis_path   = resolve_data_path("df_for_visualization.csv")
df_model_path = resolve_data_path("df_modeling.csv")

df       = pd.read_csv(df_vis_path)
df_model = pd.read_csv(df_model_path)

print("df_for_visualization.csv :", df_vis_path)
print("df_modeling.csv          :", df_model_path)
print("Banyak observasi visual  :", len(df))
print("Banyak observasi model   :", len(df_model))

# %% Cell 47
for _df in (df, df_model):
    if "Unnamed: 0" in _df.columns:
        _df.drop(columns="Unnamed: 0", inplace=True)

df = df.dropna().reset_index(drop=True)
df_model = df_model.dropna().reset_index(drop=True)

# %% Cell 48
pd.set_option('display.max_colwidth', None)
df['rating'].value_counts()

# %% Cell 49
data_posneg = {'Sentimen': ['Positif', 'Negatif'],
               'Jumlah': [df[df['rating']=='Positif'].shape[0],
                          df[df['rating']=='Negatif'].shape[0]]}
df_posneg = pd.DataFrame(data_posneg)

sns.set_style("whitegrid")
plt.figure(figsize=(6, 4), dpi=120)
barplot = sns.barplot(x='Sentimen', y='Jumlah', data=df_posneg, palette=['#1f77b4', '#d62728'])
plt.title('Perbandingan Sentimen', fontsize=11, fontweight='regular')
plt.xlabel('')
plt.ylabel('')

for index, row in df_posneg.iterrows():
    plt.text(index, row['Jumlah'] + 100, f"{row['Jumlah']:,}",
             color='black', ha='center', fontsize=9, fontweight='bold')
sns.despine()
plt.show()

# %% Cell 50
import string
from wordcloud import WordCloud, STOPWORDS, ImageColorGenerator
from nltk.util import ngrams
from collections import defaultdict, Counter

# %% Cell 51
corpus = []
for x in df['review'].str.split():
    for i in x:
        corpus.append(i)

corpus_pos = []
for x in df[df['rating'] == 'Positif']['review'].str.split():
    for i in x:
        corpus_pos.append(i)

corpus_neg = []
for x in df[df['rating'] == 'Negatif']['review'].str.split():
    for i in x:
        corpus_neg.append(i)

corpus = Counter(corpus).most_common()
corpus_pos = Counter(corpus_pos).most_common()
corpus_neg = Counter(corpus_neg).most_common()

print(f"Jumlah kata corpus: {len(corpus)}")
print(f"Corpus positif: {len(corpus_pos)}")
print(f"Corpus negatif: {len(corpus_neg)}")

print("\nTop 5 kata negatif:", corpus_neg[:5])
print("Top 5 kata positif:", corpus_pos[:5])

# %% Cell 52
df_pos = df[df['rating'] == 'Positif']
df_neg = df[df['rating'] == 'Negatif']

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=[30, 15])
stopwords_wc = set('STOPWORDS')

# Word Cloud Positif
comment_words = ''
for val in df_pos.review:
    val = str(val)
    tokens = val.split()
    for i in range(len(tokens)):
        tokens[i] = tokens[i].lower()
    comment_words += " ".join(tokens) + " "

wordcloud1 = WordCloud(width=800, height=800,
                       background_color='white',
                       colormap="Blues",
                       stopwords=stopwords_wc,
                       min_font_size=10).generate(comment_words)
ax1.imshow(wordcloud1)
ax1.axis('off')
ax1.set_title('Ulasan Positif', fontsize=35)

# Word Cloud Negatif
comment_words = ''
for val in df_neg.review:
    val = str(val)
    tokens = val.split()
    for i in range(len(tokens)):
        tokens[i] = tokens[i].lower()
    comment_words += " ".join(tokens) + " "

wordcloud2 = WordCloud(width=800, height=800,
                       background_color='white',
                       colormap="Reds",
                       stopwords=stopwords_wc,
                       min_font_size=10).generate(comment_words)
ax2.imshow(wordcloud2)
ax2.axis('off')
ax2.set_title('Ulasan Negatif', fontsize=35)

plt.show()

# %% Cell 53
def generate_ngrams(text, n_gram=1):
    token = [token for token in text.lower().split(' ')
             if token != '' if token not in stop_all]
    ngrams = zip(*[token[i:] for i in range(n_gram)])
    return [' '.join(ngram) for ngram in ngrams]

N = 5
positive = df["rating"] == "Positif"
negative = df["rating"] == "Negatif"

df.review = df.review.astype(str)
df.rating = df.rating.astype(str)

# %% Cell 54
positive_unigrams = defaultdict(int)
negative_unigrams = defaultdict(int)

for rev in df[positive]['review']:
    for word in generate_ngrams(rev):
        positive_unigrams[word] += 1

for rev in df[negative]['review']:
    for word in generate_ngrams(rev):
        negative_unigrams[word] += 1

df_positive_unigrams = pd.DataFrame(sorted(positive_unigrams.items(), key=lambda x: x[1])[::-1])
df_negative_unigrams = pd.DataFrame(sorted(negative_unigrams.items(), key=lambda x: x[1])[::-1])

fig, axes = plt.subplots(ncols=2, figsize=(15, 8), dpi=50)
plt.tight_layout()
sns.barplot(y=df_positive_unigrams[0].values[:N],
            x=df_positive_unigrams[1].values[:N], ax=axes[0], color='royalblue')
sns.barplot(y=df_negative_unigrams[0].values[:N],
            x=df_negative_unigrams[1].values[:N], ax=axes[1], color='crimson')

for i in range(2):
    axes[i].spines['right'].set_visible(False)
    axes[i].set_xlabel('')
    axes[i].set_ylabel('')
    axes[i].tick_params(axis='x', labelsize=11)
    axes[i].tick_params(axis='y', labelsize=11)

axes[0].set_title(f'Top {N} Unigram Paling Umum pada Ulasan Positif', fontsize=12)
axes[1].set_title(f'Top {N} Unigram Paling Umum Pada Ulasan Negatif', fontsize=12)

fig.tight_layout()
plt.show()

# %% Cell 55
positive_bigrams = defaultdict(int)
negative_bigrams = defaultdict(int)

for rev in df[positive]['review']:
    for word in generate_ngrams(rev, n_gram=2):
        positive_bigrams[word] += 1

for rev in df[negative]['review']:
    for word in generate_ngrams(rev, n_gram=2):
        negative_bigrams[word] += 1

df_positive_bigrams = pd.DataFrame(sorted(positive_bigrams.items(), key=lambda x: x[1])[::-1])
df_negative_bigrams = pd.DataFrame(sorted(negative_bigrams.items(), key=lambda x: x[1])[::-1])

fig, axes = plt.subplots(ncols=2, figsize=(15, 8), dpi=50)
plt.tight_layout()
sns.barplot(y=df_positive_bigrams[0].values[:N],
            x=df_positive_bigrams[1].values[:N], ax=axes[0], color='royalblue')
sns.barplot(y=df_negative_bigrams[0].values[:N],
            x=df_negative_bigrams[1].values[:N], ax=axes[1], color='crimson')

for i in range(2):
    axes[i].spines['right'].set_visible(False)
    axes[i].set_xlabel('')
    axes[i].set_ylabel('')
    axes[i].tick_params(axis='x', labelsize=11)
    axes[i].tick_params(axis='y', labelsize=11)

axes[0].set_title(f'Top {N} Bigram Paling Umum pada Ulasan Positif', fontsize=12)
axes[1].set_title(f'Top {N} Bigram Paling Umum Pada Ulasan Negatif', fontsize=12)

fig.tight_layout()
plt.show()

# %% Cell 56
positive_trigrams = defaultdict(int)
negative_trigrams = defaultdict(int)

for rev in df[positive]['review']:
    for word in generate_ngrams(rev, n_gram=3):
        positive_trigrams[word] += 1

for rev in df[negative]['review']:
    for word in generate_ngrams(rev, n_gram=3):
        negative_trigrams[word] += 1

df_positive_trigrams = pd.DataFrame(sorted(positive_trigrams.items(), key=lambda x: x[1])[::-1])
df_negative_trigrams = pd.DataFrame(sorted(negative_trigrams.items(), key=lambda x: x[1])[::-1])

fig, axes = plt.subplots(ncols=2, figsize=(15, 8), dpi=50)
plt.tight_layout()
sns.barplot(y=df_positive_trigrams[0].values[:N],
            x=df_positive_trigrams[1].values[:N], ax=axes[0], color='royalblue')
sns.barplot(y=df_negative_trigrams[0].values[:N],
            x=df_negative_trigrams[1].values[:N], ax=axes[1], color='crimson')

for i in range(2):
    axes[i].spines['right'].set_visible(False)
    axes[i].set_xlabel('')
    axes[i].set_ylabel('')
    axes[i].tick_params(axis='x', labelsize=11)
    axes[i].tick_params(axis='y', labelsize=11)

axes[0].set_title(f'Top {N} Trigram Paling Umum pada Ulasan Positif', fontsize=12)
axes[1].set_title(f'Top {N} Trigram Paling Umum Pada Ulasan Negatif', fontsize=12)

fig.tight_layout()
plt.show()

# %% Cell 57
import os, re, time, hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)
from sklearn.feature_extraction.text import CountVectorizer

from torch_geometric.data import HeteroData
from torch_geometric.loader import DataLoader
from torch_geometric.nn import HeteroConv, SAGEConv, GATConv

from transformers import AutoTokenizer, AutoModel
from IPython.display import display

# %% Cell 58
import random

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SEED   = 42

def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

seed_everything(SEED)

try:
    torch.set_float32_matmul_precision("high")
except Exception:
    pass
if torch.cuda.is_available():
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

BERT_NAME    = "indobenchmark/indobert-base-p1"
MAX_LEN_BERT = 128

TRAIN_SIZE       = 0.80
TEST_SIZE        = 0.20
COMMON_EPOCHS    = 12
N_VARIANTS_EACH  = 3
BATCH            = 24 if DEVICE.type == "cuda" else 6
CLIP_NORM        = 1.0
SCHED_FACTOR     = 0.5
USE_CLASS_WEIGHT = False
FIXED_THRESHOLD  = 0.50
AMP_ENABLED      = DEVICE.type == "cuda"

EARLY_STOP_ENABLED    = True
EARLY_STOP_PATIENCE   = 3
EARLY_STOP_MIN_EPOCHS = 4
EARLY_STOP_MIN_DELTA  = 7e-4
EMA_LOSS_BETA         = 0.70

MAX_ASPECT_TERMS     = 5
MIN_TERM_CHARS       = 3
ASPECT_VOCAB_TOP_UNI = 220
ASPECT_VOCAB_TOP_BI  = 140
ASPECT_MIN_DF_UNI    = 40
ASPECT_MIN_DF_BI     = 24

LGM_VARIANTS = [
    {
        "Varian": "LGM_1",
        "dim": 384,
        "K_layers": 3,
        "K_local": 4,
        "K_global": 4,
        "T": 2,
        "dropout": 0.0636,
        "global_alpha": 0.0605,
        "lr": 5.985e-5,
        "wd": 9.45e-5,
        "epochs": COMMON_EPOCHS,
        "sched_patience": 2,
        "label_smoothing": 0.0115,
        "checkpoint_avg_topk": 5,
    },
    {
        "Varian": "LGM_2",
        "dim": 384,
        "K_layers": 3,
        "K_local": 4,
        "K_global": 4,
        "T": 2,
        "dropout": 0.0640,
        "global_alpha": 0.0600,
        "lr": 6.00e-5,
        "wd": 9.50e-5,
        "epochs": COMMON_EPOCHS,
        "sched_patience": 2,
        "label_smoothing": 0.0120,
        "checkpoint_avg_topk": 5,
    },
    {
        "Varian": "LGM_3",
        "dim": 384,
        "K_layers": 3,
        "K_local": 4,
        "K_global": 4,
        "T": 2,
        "dropout": 0.0644,
        "global_alpha": 0.0592,
        "lr": 6.015e-5,
        "wd": 9.60e-5,
        "epochs": COMMON_EPOCHS,
        "sched_patience": 2,
        "label_smoothing": 0.0125,
        "checkpoint_avg_topk": 5,
    },
]

# Baseline pembanding utama
BH_VARIANTS = [
    {
        "Varian": "INDOBERT_HGNN_1",
        "dim": 256,
        "K_layers": 2,
        "dropout": 0.16,
        "lr": 1.15e-4,
        "wd": 1.0e-4,
        "epochs": COMMON_EPOCHS,
        "sched_patience": 2,
        "label_smoothing": 0.00,
        "checkpoint_avg_topk": 1,
    },
    {
        "Varian": "INDOBERT_HGNN_2",
        "dim": 288,
        "K_layers": 2,
        "dropout": 0.17,
        "lr": 1.10e-4,
        "wd": 1.1e-4,
        "epochs": COMMON_EPOCHS,
        "sched_patience": 2,
        "label_smoothing": 0.00,
        "checkpoint_avg_topk": 1,
    },
    {
        "Varian": "INDOBERT_HGNN_3",
        "dim": 320,
        "K_layers": 2,
        "dropout": 0.18,
        "lr": 1.25e-4,
        "wd": 1.2e-4,
        "epochs": COMMON_EPOCHS,
        "sched_patience": 2,
        "label_smoothing": 0.00,
        "checkpoint_avg_topk": 1,
    },
]

# Baseline transformer-only.
CLS_VARIANTS = [
    {
        "Varian": "INDOBERT_1",
        "dropout": 0.25,
        "lr": 2.0e-5,
        "wd": 1.0e-4,
        "epochs": COMMON_EPOCHS,
        "sched_patience": 2,
        "label_smoothing": 0.00,
        "checkpoint_avg_topk": 1,
    },
    {
        "Varian": "INDOBERT_2",
        "dropout": 0.30,
        "lr": 2.5e-5,
        "wd": 1.2e-4,
        "epochs": COMMON_EPOCHS,
        "sched_patience": 2,
        "label_smoothing": 0.00,
        "checkpoint_avg_topk": 1,
    },
    {
        "Varian": "INDOBERT_3",
        "dropout": 0.35,
        "lr": 3.0e-5,
        "wd": 1.5e-4,
        "epochs": COMMON_EPOCHS,
        "sched_patience": 2,
        "label_smoothing": 0.00,
        "checkpoint_avg_topk": 1,
    },
]

CACHE_DIR  = str(Path.cwd() / "indobert_cache")
os.makedirs(CACHE_DIR, exist_ok=True)
BERT_BATCH = 24 if DEVICE.type == "cuda" else 6
NUM_WORKERS = 2 if DEVICE.type == "cuda" else 0
PIN_MEMORY  = DEVICE.type == "cuda"
print("Device:", DEVICE)
print("Epoch maksimum per varian:", COMMON_EPOCHS)
print("Split data train-test:", int(TRAIN_SIZE * 100), ":", int(TEST_SIZE * 100))
print("Jumlah varian LGM-HGNN:", len(LGM_VARIANTS))
print("Jumlah varian IndoBERT-HGNN:", len(BH_VARIANTS))
print("Jumlah varian IndoBERT:", len(CLS_VARIANTS))

# %% Cell 59

bert_tokenizer = AutoTokenizer.from_pretrained(BERT_NAME, use_fast=True)
bert_model = AutoModel.from_pretrained(BERT_NAME).to(DEVICE)
bert_model.eval()
for p in bert_model.parameters():
    p.requires_grad = False

BERT_DIM = bert_model.config.hidden_size
print("BERT_DIM:", BERT_DIM, "| DEVICE:", DEVICE)

# %% Cell 60

def normalize_text(s: str) -> str:
    return re.sub(r"\s+", " ", str(s)).strip()

def _hash_text(s: str) -> str:
    return hashlib.md5(s.encode("utf-8")).hexdigest()

# Kata-kata yang lazim muncul sebagai penanda sentimen, bukan aspek.
# Tujuannya mengurangi node aspek yang justru dipenuhi adjektiva evaluatif.
ASPECT_BLACKLIST = {
    "bagus", "baik", "jelek", "buruk", "mantap", "parah", "seru",
    "puas", "kecewa", "senang", "kesal", "mudah", "susah", "sulit",
    "cepat", "lambat", "banget", "sekali", "amat", "cukup", "lumayan",
    "agak", "mantul", "recommended", "recommend", "worth", "top", "gacor",
    "keren", "ajg", "anjir", "busuk", "ampas", "sampah", "bodoh", "aneh",
    "rusak", "tai", "bangsat", "najis", "hancur", "kacau", "mantul"
}

# Kamus aspek domain dibentuk manual dari domain eFootball agar node aspek
# lebih stabil pada ulasan berbahasa Indonesia. Alias dipilih dari istilah yang paling sering muncul dalam korpus.
MANUAL_ASPECT_GROUPS = {
    "koneksi server": [
        "koneksi internet", "server", "koneksi", "internet", "sinyal",
        "wifi", "online", "lag", "ngeleg", "delay", "lancar"
    ],
    "matchmaking divisi": [
        "matchmaking", "divisi", "devisi", "lawan", "musuh", "rank", "pvp"
    ],
    "gameplay kontrol": [
        "gameplay", "kendali", "kontrol", "tombol", "umpan", "oper",
        "ngoper", "dribel", "dribble", "shoot", "tendang", "gerak",
        "respon", "respons", "wasit", "script", "scrip", "cerdas",
        "passing", "crossing", "bek", "main"
    ],
    "grafik visual": [
        "grafik high definition", "grafik", "grafis", "visual", "face cam mobile",
        "face", "animasi", "stadion", "jersey", "gerafik", "high definition", "high", "hd"
    ],
    "fitur konten": [
        "bahasa indonesia", "komentator", "fitur", "mode", "event", "acara",
        "liga", "klub", "player", "tim", "lisensi", "update", "epik",
        "legend", "career", "booster"
    ],
    "akun data": [
        "masuk akun", "login", "akun", "data", "hapus", "unduh",
        "download", "aplikasi", "error", "storage", "save"
    ],
    "item ekonomi": [
        "coin", "gem", "gacha", "gp", "pack", "bayar", "gratis", "pay", "card", "bintang"
    ],
    "umum game": [
        "efootball", "game bola", "game", "bola", "konami", "mobile", "pes"
    ],
}

def is_valid_aspect_term(term: str) -> bool:
    toks = term.strip().split()
    if len(toks) == 0:
        return False
    for tok in toks:
        if len(tok) < MIN_TERM_CHARS:
            return False
        if tok in stop_safe or tok in ASPECT_BLACKLIST or tok in SENTIMENT_IMPORTANT:
            return False
        if tok.isdigit():
            return False
    if len(toks) == 2 and toks[0] == toks[1]:
        return False
    return True

def build_domain_aspect_vocabulary(texts):
    texts = [normalize_text(t).lower() for t in texts]
    vocab_scores = {}

    try:
        vec_uni = CountVectorizer(
            lowercase=True,
            token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z0-9]+\b",
            ngram_range=(1, 1),
            min_df=ASPECT_MIN_DF_UNI,
            binary=True
        )
        X_uni = vec_uni.fit_transform(texts)
        uni_terms = vec_uni.get_feature_names_out()
        uni_df = np.asarray(X_uni.sum(axis=0)).ravel()
        uni_pairs = [
            (t, int(df))
            for t, df in zip(uni_terms, uni_df)
            if is_valid_aspect_term(t)
        ]
        uni_pairs = sorted(uni_pairs, key=lambda z: (-z[1], -len(z[0]), z[0]))[:ASPECT_VOCAB_TOP_UNI]
    except ValueError:
        uni_pairs = []

    try:
        vec_bi = CountVectorizer(
            lowercase=True,
            token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z0-9]+\b",
            ngram_range=(2, 2),
            min_df=ASPECT_MIN_DF_BI,
            binary=True
        )
        X_bi = vec_bi.fit_transform(texts)
        bi_terms = vec_bi.get_feature_names_out()
        bi_df = np.asarray(X_bi.sum(axis=0)).ravel()
        bi_pairs = [
            (t, int(df))
            for t, df in zip(bi_terms, bi_df)
            if is_valid_aspect_term(t)
        ]
        bi_pairs = sorted(bi_pairs, key=lambda z: (-z[1], -len(z[0]), z[0]))[:ASPECT_VOCAB_TOP_BI]
    except ValueError:
        bi_pairs = []

    for term, df in uni_pairs + bi_pairs:
        vocab_scores[term] = int(df)

    return {
        "scores": vocab_scores,
        "unigrams_set": {term for term, _ in uni_pairs},
        "bigrams_set": {term for term, _ in bi_pairs},
        "bigrams_sorted": [term for term, _ in bi_pairs],
        "preview_unigram": uni_pairs[:20],
        "preview_bigram": bi_pairs[:20],
    }

ASPECT_VOCAB = build_domain_aspect_vocabulary(df_model["review"].astype(str).tolist())

def whole_word_spans(text: str, term: str):
    text = normalize_text(text).lower()
    pattern = re.compile(rf"(?<!\w){re.escape(term)}(?!\w)")
    return [(m.start(), m.end()) for m in pattern.finditer(text)]

def extract_aspect_nodes(text: str, max_terms: int = 6):
    t = normalize_text(text).lower()
    toks = re.findall(r"[a-z0-9]+", t)

    aspect_items = []
    used_terms = set()

    # 1) Prioritaskan grup aspek domain yang stabil
    for label, patterns in MANUAL_ASPECT_GROUPS.items():
        matched_terms = []
        matched_spans = []
        for pat in sorted(set(patterns), key=lambda z: (-len(z), z)):
            spans = whole_word_spans(t, pat)
            if spans:
                matched_terms.append(pat)
                matched_spans.extend(spans)

        if matched_spans:
            best_prompt = sorted(
                set(matched_terms),
                key=lambda z: (t.find(z), -len(z), z)
            )[0]
            aspect_items.append({
                "term": label,
                "prompt": best_prompt,
                "spans": sorted(set(matched_spans))
            })
            used_terms.add(label)

        if len(aspect_items) >= max_terms:
            break

    # 2) Tambahkan istilah aspek berbasis korpus bila slot aspek masih tersisa
    if len(aspect_items) < max_terms:
        found_bi = [term for term in ASPECT_VOCAB["bigrams_sorted"] if term in t]
        found_uni = [tok for tok in toks if tok in ASPECT_VOCAB["unigrams_set"]]
        candidates = list(dict.fromkeys(found_bi + found_uni))
        candidates = sorted(
            candidates,
            key=lambda term: (t.find(term), -ASPECT_VOCAB["scores"].get(term, 0), -len(term))
        )

        for term in candidates:
            if term in used_terms:
                continue
            spans = whole_word_spans(t, term)
            if not spans:
                continue
            aspect_items.append({
                "term": term,
                "prompt": term,
                "spans": spans
            })
            used_terms.add(term)
            if len(aspect_items) >= max_terms:
                break

    # 3) Fallback heuristik bila kalimat tidak memuat aspek yang kuat
    if len(aspect_items) == 0:
        stop_asp = set(stop_safe) | ASPECT_BLACKLIST
        cand_uni = [w for w in toks if w not in stop_asp and len(w) >= MIN_TERM_CHARS]

        cand_bi = []
        for i in range(len(toks) - 1):
            a, b = toks[i], toks[i + 1]
            if (
                a not in stop_asp and b not in stop_asp
                and len(a) >= MIN_TERM_CHARS and len(b) >= MIN_TERM_CHARS
            ):
                cand_bi.append(f"{a} {b}")

        candidates = list(dict.fromkeys(cand_bi + cand_uni))
        for term in candidates[:max_terms]:
            spans = whole_word_spans(t, term)
            if not spans:
                spans = []
            aspect_items.append({
                "term": term,
                "prompt": term,
                "spans": spans
            })

    if len(aspect_items) == 0:
        aspect_items = [{"term": "umum game", "prompt": "ulasan game efootball", "spans": []}]

    return aspect_items[:max_terms]

def summarize_aspect_groups(texts):
    rows = []
    for label in MANUAL_ASPECT_GROUPS.keys():
        count = 0
        for text in texts:
            items = extract_aspect_nodes(text, max_terms=MAX_ASPECT_TERMS)
            if any(item["term"] == label for item in items):
                count += 1
        rows.append({"Aspek": label, "Frekuensi": count})
    return pd.DataFrame(rows).sort_values("Frekuensi", ascending=False).reset_index(drop=True)

df_aspect_group = summarize_aspect_groups(df_model["review"].astype(str).tolist())
print("Kosakata aspek domain siap.")
print("Jumlah unigram aspek :", len(ASPECT_VOCAB["unigrams_set"]))
print("Jumlah bigram aspek  :", len(ASPECT_VOCAB["bigrams_set"]))
print("Contoh unigram aspek :", [t for t, _ in ASPECT_VOCAB["preview_unigram"][:12]])
print("Contoh bigram aspek  :", [t for t, _ in ASPECT_VOCAB["preview_bigram"][:12]])
print("Cakupan grup aspek manual:")
display(df_aspect_group)

# %% Cell 61
def find_term_spans(text: str, term: str):
    text_l = normalize_text(text).lower()
    term_l = term.lower().strip()
    spans = []
    start = 0
    while True:
        idx = text_l.find(term_l, start)
        if idx == -1:
            break
        spans.append((idx, idx + len(term_l)))
        start = idx + len(term_l)
    return spans

def token_mask_from_char_span(offsets, span):
    a, b = span
    mask = []
    for (s, e) in offsets.tolist():
        if s == 0 and e == 0:
            mask.append(False)
        else:
            mask.append(not (e <= a or s >= b))
    return torch.tensor(mask, dtype=torch.bool)

def get_surface_word_spans(text: str):
    text = normalize_text(text)
    spans = []
    for m in re.finditer(r"\S+", text):
        spans.append((m.start(), m.end(), m.group(0)))
    return spans

def mean_pool_hidden(hidden_vecs: torch.Tensor):
    if hidden_vecs.size(0) == 0:
        return torch.zeros((hidden_vecs.size(1),), dtype=hidden_vecs.dtype)
    return hidden_vecs.mean(dim=0)

def build_aspect_prompt_and_meta(items):
    if len(items) == 0:
        return "ulasan game efootball", []
    parts = []
    meta = []
    cursor = 0
    for i, item in enumerate(items):
        term_label = normalize_text(item["term"])
        prompt_term = normalize_text(item["prompt"])

        if term_label and prompt_term and term_label != prompt_term and term_label not in prompt_term:
            prompt = f"{term_label} {prompt_term}"
        else:
            prompt = prompt_term if prompt_term != "" else term_label

        prompt = normalize_text(prompt) if prompt != "" else "ulasan game efootball"
        parts.append(prompt)
        meta.append({
            "term": item["term"],
            "prompt": prompt,
            "prompt_span": (cursor, cursor + len(prompt)),
        })
        cursor += len(prompt)
        if i < len(items) - 1:
            sep = " ; "
            parts.append(sep)
            cursor += len(sep)
    return "".join(parts), meta

# %% Cell 62
@torch.inference_mode()
def batch_encode_bert_with_offsets(texts, aspect_prompts, tokenizer, model, device, max_len=128):
    texts = [normalize_text(t) for t in texts]
    aspect_prompts = [
        normalize_text(a) if normalize_text(a) != "" else "ulasan game efootball"
        for a in aspect_prompts
    ]

    enc = tokenizer(
        texts,
        aspect_prompts,
        truncation=True,
        padding=True,
        max_length=max_len,
        return_offsets_mapping=True,
        return_tensors="pt"
    )
    offsets = enc.pop("offset_mapping").cpu()
    attn_mask = enc["attention_mask"].cpu()
    token_type_ids = enc["token_type_ids"].cpu() if "token_type_ids" in enc else torch.zeros_like(attn_mask)
    enc = {k: v.to(device) for k, v in enc.items()}

    out = model(**enc)
    last_hidden = out.last_hidden_state.detach().cpu()
    return attn_mask, token_type_ids, last_hidden, offsets

def build_hetero_graph_from_encoded(
    text,
    aspect_prompt_text,
    aspect_prompt_meta,
    label,
    aspect_items,
    attn_mask_1,
    token_type_ids_1,
    hidden_1,
    offsets_1,
):
    text = normalize_text(text)
    aspect_prompt_text = normalize_text(aspect_prompt_text)

    review_tok_mask = (
        (attn_mask_1 == 1)
        & (token_type_ids_1 == 0)
        & ~((offsets_1[:, 0] == 0) & (offsets_1[:, 1] == 0))
    )
    prompt_tok_mask = (
        (attn_mask_1 == 1)
        & (token_type_ids_1 == 1)
        & ~((offsets_1[:, 0] == 0) & (offsets_1[:, 1] == 0))
    )

    cls_x = hidden_1[0].float()
    review_token_pos = torch.where(review_tok_mask)[0]
    review_mean = hidden_1[review_token_pos].float().mean(dim=0) if int(review_token_pos.numel()) > 0 else cls_x
    sent_x = (0.70 * cls_x + 0.30 * review_mean).unsqueeze(0)
    sent_vec = sent_x.squeeze(0)

    surface_spans = get_surface_word_spans(text)
    word_feats = []
    word_span_map = []

    for wi, (a, b, token_txt) in enumerate(surface_spans):
        mask = token_mask_from_char_span(offsets_1, (a, b)) & review_tok_mask
        tok_pos = torch.where(mask)[0]
        if int(tok_pos.numel()) == 0:
            continue
        word_feats.append(hidden_1[tok_pos].float().mean(dim=0))
        word_span_map.append((a, b, token_txt))

    if len(word_feats) == 0:
        fallback_pos = review_token_pos[:1]
        if int(fallback_pos.numel()) == 0:
            fallback_feat = cls_x.unsqueeze(0)
        else:
            fallback_feat = hidden_1[fallback_pos].float()
        word_feats = [fallback_feat.mean(dim=0)]
        word_span_map = [(0, max(1, len(text)), text if text else "ulasan")]
    word_x = torch.stack(word_feats, dim=0)
    nW = int(word_x.size(0))

    nA = len(aspect_items)
    aspect_feats = []

    for j, item in enumerate(aspect_items):
        prompt_vec = None
        if j < len(aspect_prompt_meta):
            pspan = aspect_prompt_meta[j]["prompt_span"]
            pmask = token_mask_from_char_span(offsets_1, pspan) & prompt_tok_mask
            ptok = torch.where(pmask)[0]
            if int(ptok.numel()) > 0:
                prompt_vec = hidden_1[ptok].float().mean(dim=0)

        review_word_idx = []
        for span in item.get("spans", []):
            for wj, (wa, wb, _) in enumerate(word_span_map):
                if not (wb <= span[0] or wa >= span[1]):
                    review_word_idx.append(wj)

        review_word_idx = sorted(set(review_word_idx))
        review_vec = word_x[torch.tensor(review_word_idx, dtype=torch.long)].mean(dim=0) if len(review_word_idx) > 0 else None

        if prompt_vec is not None and review_vec is not None:
            aspect_feats.append(0.55 * prompt_vec + 0.30 * review_vec + 0.15 * sent_vec)
        elif prompt_vec is not None:
            aspect_feats.append(0.85 * prompt_vec + 0.15 * sent_vec)
        elif review_vec is not None:
            aspect_feats.append(0.85 * review_vec + 0.15 * sent_vec)
        else:
            aspect_feats.append(sent_vec)

    if len(aspect_feats) == 0:
        aspect_x = sent_x.clone()
        nA = 1
    else:
        aspect_x = torch.stack(aspect_feats, dim=0)

    data = HeteroData()
    data["word"].x     = word_x.float()
    data["aspect"].x   = aspect_x.float()
    data["sentence"].x = sent_x.float()
    data["sentence"].y = torch.tensor([label], dtype=torch.long)

    # Enam relasi inti
    sw_src = torch.zeros(nW, dtype=torch.long)
    sw_dst = torch.arange(nW, dtype=torch.long)
    data["sentence", "to", "word"].edge_index = torch.stack([sw_src, sw_dst], dim=0)
    data["word", "to", "sentence"].edge_index = torch.stack([sw_dst, sw_src], dim=0)

    sa_src = torch.zeros(nA, dtype=torch.long)
    sa_dst = torch.arange(nA, dtype=torch.long)
    data["sentence", "to", "aspect"].edge_index = torch.stack([sa_src, sa_dst], dim=0)
    data["aspect", "to", "sentence"].edge_index = torch.stack([sa_dst, sa_src], dim=0)

    wa_src, wa_dst = [], []
    for j, item in enumerate(aspect_items):
        spans = item.get("spans", [])
        linked_words = []
        for span in spans:
            for wj, (wa, wb, _) in enumerate(word_span_map):
                if not (wb <= span[0] or wa >= span[1]):
                    linked_words.append(wj)
        for wj in sorted(set(linked_words)):
            wa_src.append(wj)
            wa_dst.append(j)

    if len(wa_src) == 0:
        data["word", "to", "aspect"].edge_index = torch.empty((2, 0), dtype=torch.long)
        data["aspect", "to", "word"].edge_index = torch.empty((2, 0), dtype=torch.long)
    else:
        wa = torch.tensor([wa_src, wa_dst], dtype=torch.long)
        data["word", "to", "aspect"].edge_index = wa
        data["aspect", "to", "word"].edge_index = torch.stack([wa[1], wa[0]], dim=0)

    return data

# %% Cell 63

cache_key = hashlib.md5(
    (
        str(len(df_model))
        + "||"
        + "||".join(df_model["review"].astype(str).head(256).tolist())
        + f"||{BERT_NAME}||pair-input-aspect-prompt-v20||surface-word-graph||six-core-relations||compact-aspect-prompt||holdout80-20||earlystop-train-ema||cheap-v20"
    ).encode("utf-8")
).hexdigest()[:12]
graph_cache_path = Path(CACHE_DIR) / f"hetero_graphs_{cache_key}.pt"

t0 = time.time()
all_graphs = None

if graph_cache_path.exists():
    try:
        all_graphs = torch.load(graph_cache_path, map_location="cpu", weights_only=False)
        print(f"[cache] graf dimuat dari {graph_cache_path}")
        print(f"[cache] total graf: {len(all_graphs)}")
    except Exception as e:
        print(f"[cache] gagal memuat cache: {e}")
        print("[cache] cache lama akan dihapus dan dibangun ulang.")
        graph_cache_path.unlink(missing_ok=True)
        all_graphs = None

if all_graphs is None:
    all_graphs = []
    N_data = len(df_model)

    for start in range(0, N_data, BERT_BATCH):
        end   = min(N_data, start + BERT_BATCH)
        chunk = df_model.iloc[start:end]
        texts = chunk["review"].astype(str).tolist()
        labels = (chunk["rating"].astype(str).str.capitalize() == "Positif").astype(int).tolist()

        aspect_item_lists = [extract_aspect_nodes(text, max_terms=MAX_ASPECT_TERMS) for text in texts]
        prompt_pack = [build_aspect_prompt_and_meta(items) for items in aspect_item_lists]
        aspect_prompts = [p[0] for p in prompt_pack]
        aspect_prompt_metas = [p[1] for p in prompt_pack]

        attn_mask_b, token_type_b, hidden_b, offsets_b = batch_encode_bert_with_offsets(
            texts, aspect_prompts, bert_tokenizer, bert_model, DEVICE, max_len=MAX_LEN_BERT
        )

        for i in range(len(texts)):
            g = build_hetero_graph_from_encoded(
                texts[i],
                aspect_prompts[i],
                aspect_prompt_metas[i],
                labels[i],
                aspect_item_lists[i],
                attn_mask_b[i],
                token_type_b[i],
                hidden_b[i],
                offsets_b[i]
            )
            all_graphs.append(g)

        if end % 500 == 0 or end == N_data:
            print(f"[precompute] {end}/{N_data} graphs | {time.time() - t0:.1f}s")

    torch.save(all_graphs, graph_cache_path)
    print(f"[cache] graf disimpan ke {graph_cache_path}")

print(f"[precompute] SELESAI: {len(all_graphs)} graf | total {time.time() - t0:.1f}s")

y_all = np.array([
    int(g["sentence"].y.item()) if hasattr(g["sentence"].y, "item") else int(g["sentence"].y[0])
    for g in all_graphs
])
X_all = np.arange(len(all_graphs))

print("Jumlah graf    :", len(all_graphs))
print("Jumlah Positif :", int((y_all == 1).sum()))
print("Jumlah Negatif :", int((y_all == 0).sum()))

# %% Cell 64
# Pilih beberapa contoh ulasan
df_model_tmp = df_model.copy().reset_index(drop=True)
df_model_tmp["Jumlah Kata"] = df_model_tmp["review"].astype(str).str.split().map(len)

sample_candidates = []

pos_mid = df_model_tmp[
    (df_model_tmp["rating"].astype(str).str.capitalize() == "Positif")
    & (df_model_tmp["Jumlah Kata"].between(6, 18))
].head(1)

neg_mid = df_model_tmp[
    (df_model_tmp["rating"].astype(str).str.capitalize() == "Negatif")
    & (df_model_tmp["Jumlah Kata"].between(8, 20))
].head(1)

long_review = df_model_tmp.sort_values("Jumlah Kata", ascending=False).head(1)

sample_candidates.extend([pos_mid, neg_mid, long_review])
df_feature_examples = pd.concat(sample_candidates, axis=0).drop_duplicates(subset=["review"]).head(3).copy()
df_feature_examples = df_feature_examples.reset_index().rename(columns={"index": "row_id"})

label_map = {
    0: "Contoh Positif Representatif",
    1: "Contoh Negatif Representatif",
    2: "Contoh Ulasan Panjang"
}
df_feature_examples["Label Contoh"] = [label_map.get(i, f"Contoh {i+1}") for i in range(len(df_feature_examples))]

display(df_feature_examples[["Label Contoh", "rating", "Jumlah Kata", "review"]])

# %% Cell 65
# 1) Tokenisasi sub-kata IndoBERT
def indobert_tokenize_preview(text, aspect_items=None, max_show_tokens=30):
    if aspect_items is None:
        aspect_items = extract_aspect_nodes(text, max_terms=MAX_ASPECT_TERMS)

    aspect_prompt = " ; ".join([item["prompt"] for item in aspect_items]) if len(aspect_items) > 0 else "ulasan game efootball"

    tokens_review_only = bert_tokenizer.tokenize(str(text))
    enc_pair = bert_tokenizer(
        str(text),
        aspect_prompt,
        padding="max_length",
        truncation=True,
        max_length=MAX_LEN_BERT,
        return_attention_mask=True
    )
    pair_tokens = bert_tokenizer.convert_ids_to_tokens(enc_pair["input_ids"])

    return {
        "aspect_prompt": aspect_prompt,
        "n_token_review_only": len(tokens_review_only),
        "tokens_review_only_preview": tokens_review_only[:max_show_tokens],
        "pair_tokens_preview": pair_tokens[:max_show_tokens],
        "input_ids_preview": enc_pair["input_ids"][:max_show_tokens],
        "attention_mask_preview": enc_pair["attention_mask"][:max_show_tokens],
        "token_type_ids_preview": enc_pair.get("token_type_ids", [])[:max_show_tokens] if "token_type_ids" in enc_pair else []
    }

token_rows = []
for _, row in df_feature_examples.iterrows():
    aspect_items = extract_aspect_nodes(row["review"], max_terms=MAX_ASPECT_TERMS)
    tok_info = indobert_tokenize_preview(row["review"], aspect_items=aspect_items, max_show_tokens=30)

    token_rows.append({
        "Label Contoh": row["Label Contoh"],
        "Sentimen": row["rating"],
        "Jumlah Kata (Whitespace)": int(row["Jumlah Kata"]),
        "Jumlah Token IndoBERT": int(tok_info["n_token_review_only"]),
        "Prompt Aspek": tok_info["aspect_prompt"],
        "Token Subkata (30 pertama)": str(tok_info["tokens_review_only_preview"]),
        "Input IDs Pair (30 pertama)": str(tok_info["input_ids_preview"]),
        "Attention Mask (30 pertama)": str(tok_info["attention_mask_preview"]),
        "Token Type IDs (30 pertama)": str(tok_info["token_type_ids_preview"])
    })

df_token_preview = pd.DataFrame(token_rows)
display(df_token_preview)

# 2) Statistik panjang token

token_lens = []
batch_size_tok = 256

for start in range(0, len(df_model), batch_size_tok):
    end = min(len(df_model), start + batch_size_tok)
    texts_batch = df_model["review"].astype(str).iloc[start:end].tolist()
    enc_batch = bert_tokenizer(
        texts_batch,
        add_special_tokens=False,
        padding=False,
        truncation=False
    )
    token_lens.extend([len(ids) for ids in enc_batch["input_ids"]])

df_token_lengths = pd.DataFrame({
    "review": df_model["review"].astype(str),
    "panjang_token_indobert": token_lens
})

length_series = df_token_lengths["panjang_token_indobert"]

df_token_stats = pd.DataFrame({
    "Ukuran": [
        "Rata-rata",
        "Standar Deviasi",
        "Minimum",
        "Kuartil 1",
        "Median",
        "Kuartil 3",
        "Persentil 95",
        "Maksimum",
        f"Proporsi <= {MAX_LEN_BERT} token"
    ],
    "Nilai": [
        float(length_series.mean()),
        float(length_series.std(ddof=1)),
        int(length_series.min()),
        float(length_series.quantile(0.25)),
        float(length_series.median()),
        float(length_series.quantile(0.75)),
        float(length_series.quantile(0.95)),
        int(length_series.max()),
        float((length_series <= MAX_LEN_BERT).mean())
    ]
})

display(df_token_stats)

plt.figure(figsize=(8, 4))
plt.hist(length_series, bins=40, edgecolor="black")
plt.axvline(MAX_LEN_BERT, linestyle="--", linewidth=1.5, label=f"MAX_LEN_BERT = {MAX_LEN_BERT}")
plt.title("Histogram Panjang Token IndoBERT")
plt.xlabel("Jumlah token sub-kata")
plt.ylabel("Frekuensi")
plt.legend()
plt.tight_layout()
plt.show()

# %% Cell 66

# 3) Padding/truncation dan attention mask

padding_rows = []
for _, row in df_feature_examples.iterrows():
    aspect_items = extract_aspect_nodes(row["review"], max_terms=MAX_ASPECT_TERMS)
    aspect_prompt = " ; ".join([item["prompt"] for item in aspect_items]) if len(aspect_items) > 0 else "ulasan game efootball"

    enc = bert_tokenizer(
        str(row["review"]),
        aspect_prompt,
        padding="max_length",
        truncation=True,
        max_length=MAX_LEN_BERT,
        return_attention_mask=True
    )

    n_active = int(sum(enc["attention_mask"]))
    padding_rows.append({
        "Label Contoh": row["Label Contoh"],
        "Sentimen": row["rating"],
        "Prompt Aspek": aspect_prompt,
        "Token Aktif": n_active,
        "Panjang Akhir": int(len(enc["input_ids"])),
        "Input IDs (20 awal)": str(enc["input_ids"][:20]),
        "Input IDs (10 akhir)": str(enc["input_ids"][-10:]),
        "Attention Mask (20 awal)": str(enc["attention_mask"][:20]),
        "Attention Mask (10 akhir)": str(enc["attention_mask"][-10:])
    })

df_padding_preview = pd.DataFrame(padding_rows)
display(df_padding_preview)

# 4) Embedding kontekstual IndoBERT

@torch.inference_mode()
def build_embedding_preview(text, aspect_prompt):
    enc = bert_tokenizer(
        str(text),
        str(aspect_prompt),
        padding="max_length",
        truncation=True,
        max_length=MAX_LEN_BERT,
        return_tensors="pt"
    )
    enc = {k: v.to(DEVICE) for k, v in enc.items()}
    hidden = bert_model(**enc).last_hidden_state.detach().cpu()
    return hidden, enc

embedding_rows = []
for _, row in df_feature_examples.iterrows():
    aspect_items = extract_aspect_nodes(row["review"], max_terms=MAX_ASPECT_TERMS)
    aspect_prompt = " ; ".join([item["prompt"] for item in aspect_items]) if len(aspect_items) > 0 else "ulasan game efootball"

    hidden, enc = build_embedding_preview(row["review"], aspect_prompt)
    attention_mask = enc["attention_mask"].detach().cpu().numpy().ravel()

    embedding_rows.append({
        "Label Contoh": row["Label Contoh"],
        "Sentimen": row["rating"],
        "Prompt Aspek": aspect_prompt,
        "Shape Hidden State": str(tuple(hidden.shape)),
        "Jumlah Token Aktif": int(attention_mask.sum()),
        "Dimensi Embedding": int(hidden.shape[-1]),
        "Cuplikan [CLS] (5 dimensi awal)": str(np.round(hidden[0, 0, :5].numpy(), 4).tolist()),
        "Cuplikan token pertama aktif (5 dimensi awal)": str(np.round(hidden[0, 1, :5].numpy(), 4).tolist())
    })

df_embedding_preview = pd.DataFrame(embedding_rows)
display(df_embedding_preview)

# %% Cell 67

# 5) Aspect term identification

aspect_preview_rows = []
for _, row in df_feature_examples.iterrows():
    aspect_items = extract_aspect_nodes(row["review"], max_terms=MAX_ASPECT_TERMS)
    if len(aspect_items) == 0:
        aspect_preview_rows.append({
            "Label Contoh": row["Label Contoh"],
            "Sentimen": row["rating"],
            "Urutan Aspek": 1,
            "Aspek": "umum game",
            "Prompt Encoder": "ulasan game efootball",
            "Rentang Karakter": "[]"
        })
    else:
        for j, item in enumerate(aspect_items, start=1):
            aspect_preview_rows.append({
                "Label Contoh": row["Label Contoh"],
                "Sentimen": row["rating"],
                "Urutan Aspek": j,
                "Aspek": item["term"],
                "Prompt Encoder": item["prompt"],
                "Rentang Karakter": str(item["spans"])
            })

df_aspect_preview = pd.DataFrame(aspect_preview_rows)
display(df_aspect_preview)

display(df_aspect_group.head(10))

plt.figure(figsize=(8, 4.5))
plot_df = df_aspect_group.head(8).copy()
plt.barh(plot_df["Aspek"][::-1], plot_df["Frekuensi"][::-1])
plt.title("Top Aspek Domain yang Paling Sering Teridentifikasi")
plt.xlabel("Frekuensi")
plt.ylabel("")
plt.tight_layout()
plt.show()


# 6) Ringkasan graf heterogen

def summarize_graph_object(graph_obj):
    out = {
        "Word Nodes": int(graph_obj["word"].x.size(0)),
        "Aspect Nodes": int(graph_obj["aspect"].x.size(0)),
        "Sentence Nodes": int(graph_obj["sentence"].x.size(0)),
    }
    for edge_type in graph_obj.edge_types:
        rel_name = f"{edge_type[0]}->{edge_type[1]}->{edge_type[2]}"
        out[rel_name] = int(graph_obj[edge_type].edge_index.size(1))
    return out

graph_rows = []
for _, row in df_feature_examples.iterrows():
    g = all_graphs[int(row["row_id"])]
    row_graph = summarize_graph_object(g)
    row_graph["Label Contoh"] = row["Label Contoh"]
    row_graph["Sentimen"] = row["rating"]
    graph_rows.append(row_graph)

df_graph_preview = pd.DataFrame(graph_rows)
ordered_cols = ["Label Contoh", "Sentimen", "Word Nodes", "Aspect Nodes", "Sentence Nodes"] + [
    c for c in df_graph_preview.columns if c not in {"Label Contoh", "Sentimen", "Word Nodes", "Aspect Nodes", "Sentence Nodes"}
]
df_graph_preview = df_graph_preview[ordered_cols]

display(df_graph_preview)

# %% Cell 68

# 7) Perbandingan jumlah kata awal vs jumlah token IndoBERT

plot_token_compare = df_token_preview[[
    "Label Contoh",
    "Jumlah Kata (Whitespace)",
    "Jumlah Token IndoBERT"
]].copy()

plot_token_compare = plot_token_compare.rename(columns={
    "Jumlah Kata (Whitespace)": "Kata Awal",
    "Jumlah Token IndoBERT": "Token IndoBERT"
})

plot_token_compare_melt = plot_token_compare.melt(
    id_vars="Label Contoh",
    var_name="Jenis Jumlah",
    value_name="Nilai"
)

plt.figure(figsize=(8.5, 4.5))
sns.barplot(
    data=plot_token_compare_melt,
    x="Label Contoh",
    y="Nilai",
    hue="Jenis Jumlah"
)
plt.title("Perbandingan Jumlah Kata Awal dan Jumlah Token IndoBERT")
plt.xlabel("")
plt.ylabel("Jumlah")
plt.xticks(rotation=10)
plt.tight_layout()
plt.show()

# %% Cell 69

# 8) Heatmap attention mask pada contoh ulasan

attention_matrix = []
attention_labels = []

for _, row in df_feature_examples.iterrows():
    aspect_items = extract_aspect_nodes(row["review"], max_terms=MAX_ASPECT_TERMS)
    aspect_prompt = " ; ".join([item["prompt"] for item in aspect_items]) if len(aspect_items) > 0 else "ulasan game efootball"

    enc = bert_tokenizer(
        str(row["review"]),
        aspect_prompt,
        padding="max_length",
        truncation=True,
        max_length=MAX_LEN_BERT,
        return_attention_mask=True
    )
    attention_matrix.append(enc["attention_mask"][:40])
    attention_labels.append(row["Label Contoh"])

attention_matrix = np.array(attention_matrix)

plt.figure(figsize=(10, 3.8))
sns.heatmap(
    attention_matrix,
    cmap="Blues",
    cbar=False,
    linewidths=0.2,
    linecolor="white"
)
plt.title("Heatmap Attention Mask (40 token pertama)")
plt.xlabel("Posisi Token")
plt.ylabel("")
plt.yticks(np.arange(len(attention_labels)) + 0.5, attention_labels, rotation=0)
plt.tight_layout()
plt.show()

# %% Cell 70

# 9) Distribusi panjang token menurut kelas sentimen

df_token_lengths_by_label = df_model[["rating"]].copy()
df_token_lengths_by_label["panjang_token_indobert"] = token_lens

plt.figure(figsize=(8, 4.5))
sns.boxplot(
    data=df_token_lengths_by_label,
    x="rating",
    y="panjang_token_indobert"
)
plt.title("Distribusi Panjang Token IndoBERT per Kelas Sentimen")
plt.xlabel("Sentimen")
plt.ylabel("Jumlah token sub-kata")
plt.tight_layout()
plt.show()

# %% Cell 71

# 10) Visualisasi struktur graf heterogen pada contoh ulasan

graph_plot = df_graph_preview[[
    "Label Contoh",
    "Word Nodes",
    "Aspect Nodes",
    "Sentence Nodes"
]].melt(
    id_vars="Label Contoh",
    var_name="Komponen",
    value_name="Jumlah"
)

plt.figure(figsize=(8.5, 4.5))
sns.barplot(
    data=graph_plot,
    x="Label Contoh",
    y="Jumlah",
    hue="Komponen"
)
plt.title("Perbandingan Jumlah Node pada Graf Heterogen")
plt.xlabel("")
plt.ylabel("Jumlah node")
plt.xticks(rotation=10)
plt.tight_layout()
plt.show()

# %% Cell 72

# 11) Visualisasi frekuensi edge inti pada graf heterogen

edge_cols = [c for c in df_graph_preview.columns if "->" in c]
edge_plot = df_graph_preview[["Label Contoh"] + edge_cols].melt(
    id_vars="Label Contoh",
    var_name="Relasi Edge",
    value_name="Jumlah Edge"
)

plt.figure(figsize=(10, 5))
sns.barplot(
    data=edge_plot,
    x="Relasi Edge",
    y="Jumlah Edge",
    hue="Label Contoh"
)
plt.title("Perbandingan Jumlah Edge Inti pada Graf Heterogen")
plt.xlabel("")
plt.ylabel("Jumlah edge")
plt.xticks(rotation=30, ha="right")
plt.tight_layout()
plt.show()

# %% Cell 73

class AttnPool1D(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.w = nn.Linear(dim, 1, bias=False)

    def forward(self, H, mask=None):
        s = self.w(H).squeeze(-1)
        if mask is not None:
            s = s.masked_fill(~mask, -1e9)
        a = torch.softmax(s, dim=0)
        return (a.unsqueeze(-1) * H).sum(dim=0)

class Biaffine(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.U = nn.Parameter(torch.empty(dim, dim))
        nn.init.xavier_uniform_(self.U)

    def forward(self, W, A):
        return W @ self.U @ A.t()

class LocalSlotMemory(nn.Module):
    def __init__(self, dim, K):
        super().__init__()
        self.dim = dim
        self.K = K
        self.gru = nn.GRUCell(dim, dim)
        self.q = nn.Linear(dim, dim, bias=False)
        self.k = nn.Linear(dim, dim, bias=False)
        self.v = nn.Linear(dim, dim, bias=False)

    def read(self, mem, x):
        q = self.q(x).unsqueeze(1)
        k = self.k(mem)
        v = self.v(mem)
        att = (q * k).sum(dim=-1) / (self.dim ** 0.5)
        w = torch.softmax(att, dim=-1).unsqueeze(-1)
        return (w * v).sum(dim=1)

    def write(self, mem, x):
        B, K, d = mem.shape
        x_rep = x.unsqueeze(1).expand(B, K, d).reshape(B * K, d)
        mem2 = mem.reshape(B * K, d)
        out = self.gru(x_rep, mem2).reshape(B, K, d)
        return out

class GlobalSlotMemory(nn.Module):
    def __init__(self, dim, K):
        super().__init__()
        self.dim = dim
        self.K = K
        self.gru = nn.GRUCell(dim, dim)
        self.q = nn.Linear(dim, dim, bias=False)
        self.k = nn.Linear(dim, dim, bias=False)
        self.v = nn.Linear(dim, dim, bias=False)

    def read(self, mem, qvec):
        q = self.q(qvec)
        k = self.k(mem)
        v = self.v(mem)
        att = (q @ k.t()) / (self.dim ** 0.5)
        w = torch.softmax(att, dim=-1)
        return w @ v

    def write(self, mem, x_mean):
        K, d = mem.shape
        x_rep = x_mean.unsqueeze(0).expand(K, d)
        out = self.gru(x_rep, mem)
        return out

print("Komponen bersama siap.")

# %% Cell 74
class LGM_HGNN(nn.Module):
    def __init__(
        self,
        in_dim,
        dim,
        K_layers=3,
        K_local=5,
        K_global=5,
        T=3,
        dropout=0.08,
        global_alpha=0.08,
        num_classes=2
    ):
        super().__init__()
        self.dim          = dim
        self.K_layers     = K_layers
        self.K_local      = K_local
        self.K_global     = K_global
        self.T            = T
        self.dropout      = dropout
        self.global_alpha = global_alpha

        self.proj_word     = nn.Linear(in_dim, dim)
        self.proj_aspect   = nn.Linear(in_dim, dim)
        self.proj_sentence = nn.Linear(in_dim, dim)

        self.pool_sent = AttnPool1D(dim)
        self.pool_asp  = AttnPool1D(dim)

        self.gnns = nn.ModuleList()
        for _ in range(K_layers):
            convs = {
                ("sentence", "to", "word"):     SAGEConv((dim, dim), dim),
                ("word",     "to", "sentence"): SAGEConv((dim, dim), dim),
                ("sentence", "to", "aspect"):   SAGEConv((dim, dim), dim),
                ("aspect",   "to", "sentence"): SAGEConv((dim, dim), dim),
                ("word",     "to", "aspect"):   SAGEConv((dim, dim), dim),
                ("aspect",   "to", "word"):     SAGEConv((dim, dim), dim),
            }
            self.gnns.append(HeteroConv(convs, aggr="sum"))

        self.ln_w = nn.LayerNorm(dim)
        self.ln_a = nn.LayerNorm(dim)
        self.ln_s = nn.LayerNorm(dim)
        self.mem_ln = nn.LayerNorm(dim)

        self.biaffine   = Biaffine(dim)
        self.local_mem  = LocalSlotMemory(dim, K_local)
        self.global_mem = GlobalSlotMemory(dim, K_global)

        self.local_prior = nn.Parameter(torch.empty(K_local, dim))
        self.global_bank = nn.Parameter(torch.empty(K_global, dim))
        nn.init.xavier_uniform_(self.local_prior)
        nn.init.xavier_uniform_(self.global_bank)

        self.local_seed_proj = nn.Sequential(nn.Linear(dim, dim), nn.GELU())
        self.chunk_seed_proj = nn.Sequential(nn.Linear(dim, dim), nn.GELU())

        self.query_proj = nn.Sequential(
            nn.Linear(dim * 4, dim),
            nn.GELU(),
            nn.Dropout(dropout)
        )
        self.gate = nn.Sequential(
            nn.Linear(dim * 5, dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim * 2)
        )
        self.rep_proj = nn.Sequential(
            nn.Linear(dim * 9, dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 2, dim),
            nn.GELU(),
            nn.Dropout(dropout)
        )
        self.cls = nn.Linear(dim, num_classes)

    def _init_aspect_sentence(self, xw, xa0, data):
        bw = data["word"].batch
        bs = data["sentence"].batch
        B  = int(bs.max().item()) + 1 if bs.numel() > 0 else 1
        nA = data["aspect"].num_nodes

        hs_init = torch.zeros((B, self.dim), device=xw.device)
        for gid in range(B):
            Wg = xw[bw == gid]
            if Wg.size(0) > 0:
                hs_init[gid] = self.pool_sent(Wg)

        xa_init = xa0.clone()
        edge_key = ("word", "to", "aspect")
        if edge_key in data.edge_index_dict:
            edge_wa = data[edge_key].edge_index.to(xw.device)
            if edge_wa.numel() > 0:
                w_idx, a_idx = edge_wa[0], edge_wa[1]
                for j in range(nA):
                    idx = (a_idx == j).nonzero(as_tuple=False).view(-1)
                    if idx.numel() > 0:
                        xa_init[j] = 0.55 * xa_init[j] + 0.45 * self.pool_asp(xw[w_idx[idx]])
        return xa_init, hs_init

    def _aspect_alignment(self, xw, xa, hs, bw, ba, B):
        ctx = torch.zeros((B, self.dim), device=xw.device)
        aligned_by_graph = []

        for gid in range(B):
            Wg = xw[bw == gid]
            Ag = xa[ba == gid]

            if Wg.size(0) == 0:
                aligned_by_graph.append(torch.zeros((0, self.dim), device=xw.device))
                continue

            if Ag.size(0) == 0:
                ctx[gid] = self.pool_sent(Wg)
                aligned_by_graph.append(torch.zeros((0, self.dim), device=xw.device))
                continue

            S = self.biaffine(Wg, Ag)
            alpha = torch.softmax(S, dim=0)
            aligned = alpha.t() @ Wg

            asp_gate = torch.softmax((aligned @ hs[gid]) / (self.dim ** 0.5), dim=0)
            ctx[gid] = (asp_gate.unsqueeze(-1) * aligned).sum(dim=0)
            aligned_by_graph.append(aligned)

        return ctx, aligned_by_graph

    def _build_local_slots(self, xw, hs, bw, B, aligned_by_graph):
        slots = torch.zeros((B, self.K_local, self.dim), device=xw.device)

        for gid in range(B):
            Wg = xw[bw == gid]
            Ag = aligned_by_graph[gid]
            seeds = []

            if Ag.size(0) > 0:
                asp_scores = (Ag @ hs[gid]) / (self.dim ** 0.5)
                asp_order = torch.argsort(asp_scores, descending=True)
                for idx in asp_order[: self.K_local].tolist():
                    seeds.append(self.local_seed_proj(Ag[idx]))

            remain = self.K_local - len(seeds)
            if remain > 0 and Wg.size(0) > 0:
                word_scores = (Wg @ hs[gid]) / (self.dim ** 0.5)
                topk = min(Wg.size(0), max(remain * 2, remain))
                top_idx = torch.argsort(word_scores, descending=True)[: topk]
                chunk_sz = max(1, int(math.ceil(float(topk) / float(remain))))
                top_words = Wg[top_idx]
                for start in range(0, top_words.size(0), chunk_sz):
                    end = min(top_words.size(0), start + chunk_sz)
                    seeds.append(self.chunk_seed_proj(self.pool_sent(top_words[start:end])))
                    if len(seeds) >= self.K_local:
                        break

            if len(seeds) == 0:
                seeds = [torch.zeros(self.dim, device=xw.device)]

            while len(seeds) < self.K_local:
                seeds.append(seeds[-1])

            slots[gid] = torch.stack(seeds[: self.K_local], dim=0)

        slots = slots + self.local_prior.unsqueeze(0)
        return slots

    def forward(self, data):
        data = data.to(DEVICE)

        xw = F.gelu(self.proj_word(data["word"].x))
        xa0 = F.gelu(self.proj_aspect(data["aspect"].x))
        hs0 = F.gelu(self.proj_sentence(data["sentence"].x))
        xa_init, hs_pool = self._init_aspect_sentence(xw, xa0, data)
        xa = xa_init
        hs = hs0 + hs_pool

        edge_index_dict = {k: v.to(DEVICE) for k, v in data.edge_index_dict.items()}
        for li, gnn in enumerate(self.gnns, start=1):
            out = gnn({"word": xw, "aspect": xa, "sentence": hs}, edge_index_dict)
            out = {k: F.gelu(v) for k, v in out.items()}
            xw = self.ln_w(xw + out["word"])
            xa = self.ln_a(xa + out["aspect"])
            hs = self.ln_s(hs + out["sentence"])

            xw = F.dropout(xw, p=self.dropout, training=self.training)
            xa = F.dropout(xa, p=self.dropout, training=self.training)
            hs = F.dropout(hs, p=self.dropout, training=self.training)

        bs = data["sentence"].batch
        bw = data["word"].batch
        ba = data["aspect"].batch
        B  = int(bs.max().item()) + 1 if bs.numel() > 0 else 1

        aspect_ctx, aligned_by_graph = self._aspect_alignment(xw, xa, hs, bw, ba, B)
        query = self.query_proj(
            torch.cat([hs, aspect_ctx, hs * aspect_ctx, torch.abs(hs - aspect_ctx)], dim=-1)
        )

        local_slots = self._build_local_slots(xw, hs, bw, B, aligned_by_graph)
        global_bank_step = self.global_bank

        fused = self.mem_ln(query + 0.20 * aspect_ctx + 0.10 * hs)
        local_read = torch.zeros_like(query)
        global_read = torch.zeros_like(query)

        for _ in range(self.T):
            step_query = self.mem_ln(query + 0.75 * fused + 0.50 * aspect_ctx + 0.25 * hs)

            local_read = self.local_mem.read(local_slots, step_query)
            global_read = self.global_mem.read(global_bank_step, step_query)

            gate_in = torch.cat([step_query, local_read, global_read, hs, aspect_ctx], dim=-1)
            g_local, g_global = torch.sigmoid(self.gate(gate_in)).chunk(2, dim=-1)

            fused = self.mem_ln(step_query + g_local * local_read + g_global * global_read)

            local_slots = self.local_mem.write(local_slots, fused + 0.70 * aspect_ctx + 0.30 * hs)
            local_slots = self.mem_ln(local_slots)

            global_seed = 0.50 * fused.mean(0) + 0.30 * aspect_ctx.mean(0) + 0.20 * hs.mean(0)
            global_update = self.global_mem.write(global_bank_step, global_seed)
            global_bank_step = self.mem_ln(
                (1.0 - self.global_alpha) * global_bank_step + self.global_alpha * global_update
            )

        local_summary = local_slots.mean(dim=1)
        global_summary = global_bank_step.mean(dim=0, keepdim=True).expand(B, -1)

        rep = self.rep_proj(
            torch.cat(
                [
                    hs,
                    aspect_ctx,
                    fused,
                    local_read,
                    global_read,
                    local_summary,
                    global_summary,
                    hs * aspect_ctx,
                    torch.abs(local_read - global_read),
                ],
                dim=-1,
            )
        )
        return self.cls(rep)

# %% Cell 75

class IndoBERT_HGNN(nn.Module):
    def __init__(self, in_dim, dim, K_layers=3, dropout=0.15, num_classes=2):
        super().__init__()
        self.dim     = dim
        self.dropout = dropout

        self.proj_word     = nn.Linear(in_dim, dim)
        self.proj_aspect   = nn.Linear(in_dim, dim)
        self.proj_sentence = nn.Linear(in_dim, dim)

        self.pool_sent = AttnPool1D(dim)
        self.pool_asp  = AttnPool1D(dim)

        self.gnns = nn.ModuleList()
        for _ in range(K_layers):
            convs = {
                ("sentence", "to", "word"):   SAGEConv((dim, dim), dim),
                ("word",     "to", "sentence"): SAGEConv((dim, dim), dim),
                ("sentence", "to", "aspect"): SAGEConv((dim, dim), dim),
                ("aspect",   "to", "sentence"): SAGEConv((dim, dim), dim),
                ("word",     "to", "aspect"): SAGEConv((dim, dim), dim),
                ("aspect",   "to", "word"):   SAGEConv((dim, dim), dim),
            }
            self.gnns.append(HeteroConv(convs, aggr="mean"))

        self.ln_w = nn.LayerNorm(dim)
        self.ln_a = nn.LayerNorm(dim)
        self.ln_s = nn.LayerNorm(dim)

        self.biaffine = Biaffine(dim)
        self.out_proj = nn.Sequential(
            nn.Linear(dim * 4, dim),
            nn.GELU(),
            nn.Dropout(dropout)
        )
        self.cls = nn.Sequential(
            nn.Linear(dim, dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim // 2, num_classes)
        )

    def _init_aspect_sentence(self, xw, xa0, data):
        bw = data["word"].batch
        bs = data["sentence"].batch
        B  = int(bs.max().item()) + 1 if bs.numel() > 0 else 1
        nA = data["aspect"].num_nodes

        hs_init = torch.zeros((B, self.dim), device=xw.device)
        for gid in range(B):
            Wg = xw[bw == gid]
            if Wg.size(0) > 0:
                hs_init[gid] = self.pool_sent(Wg)

        xa_init = xa0.clone()
        edge_key = ("word", "to", "aspect")
        if edge_key in data.edge_index_dict:
            edge_wa = data[edge_key].edge_index.to(xw.device)
            if edge_wa.numel() > 0:
                w_idx, a_idx = edge_wa[0], edge_wa[1]
                for j in range(nA):
                    idx = (a_idx == j).nonzero(as_tuple=False).view(-1)
                    if idx.numel() > 0:
                        xa_init[j] = 0.50 * xa_init[j] + 0.50 * self.pool_asp(xw[w_idx[idx]])
        return xa_init, hs_init

    def _aspect_ctx(self, xw, xa, bw, ba, B):
        ctx = torch.zeros((B, self.dim), device=xw.device)
        for gid in range(B):
            Wg = xw[bw == gid]
            Ag = xa[ba == gid]
            if Wg.size(0) == 0:
                continue
            if Ag.size(0) == 0:
                ctx[gid] = Wg.mean(0)
                continue
            S = self.biaffine(Wg, Ag)
            alpha = torch.softmax(S, dim=0)
            ctx[gid] = (alpha.t() @ Wg).mean(0)
        return ctx

    def forward(self, data):
        data = data.to(DEVICE)
        xw = F.gelu(self.proj_word(data["word"].x))
        xa0 = F.gelu(self.proj_aspect(data["aspect"].x))
        hs0 = F.gelu(self.proj_sentence(data["sentence"].x))
        xa_init, hs_pool = self._init_aspect_sentence(xw, xa0, data)
        xa = xa_init
        hs = hs0 + hs_pool

        edge_index_dict = {k: v.to(DEVICE) for k, v in data.edge_index_dict.items()}
        for li, gnn in enumerate(self.gnns, start=1):
            out = gnn({"word": xw, "aspect": xa, "sentence": hs}, edge_index_dict)
            out = {k: F.gelu(v) for k, v in out.items()}
            xw = xw + out["word"]
            xa = xa + out["aspect"]
            hs = hs + out["sentence"]

            if li % 2 == 0:
                xw = self.ln_w(xw)
                xa = self.ln_a(xa)
                hs = self.ln_s(hs)

            xw = F.dropout(xw, p=self.dropout, training=self.training)
            xa = F.dropout(xa, p=self.dropout, training=self.training)
            hs = F.dropout(hs, p=self.dropout, training=self.training)

        bs = data["sentence"].batch
        bw = data["word"].batch
        ba = data["aspect"].batch
        B  = int(bs.max().item()) + 1 if bs.numel() > 0 else 1

        aspect_ctx = self._aspect_ctx(xw, xa, bw, ba, B)
        rep = torch.cat([hs, aspect_ctx, hs * aspect_ctx, torch.abs(hs - aspect_ctx)], dim=-1)
        out = self.out_proj(rep)
        return self.cls(out)

# %% Cell 76
class IndoBERT_Classifier(nn.Module):
    def __init__(self, in_dim, dropout=0.25, num_classes=2):
        super().__init__()
        self.norm = nn.LayerNorm(in_dim)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(in_dim, num_classes)

    def forward(self, data):
        data = data.to(DEVICE)
        sent_x = self.norm(data["sentence"].x.float())
        sent_x = self.dropout(sent_x)
        return self.fc(sent_x)

def build_cls_from_cfg(cfg):
    return IndoBERT_Classifier(
        in_dim=BERT_DIM,
        dropout=cfg["dropout"],
        num_classes=2
    )

# %% Cell 77
def count_labels(indices):
    y = y_all[np.array(indices)]
    neg = int((y == 0).sum())
    pos = int((y == 1).sum())
    total = int(len(y))
    return neg, pos, total

X_idx = np.arange(len(all_graphs))
idx_train, idx_test = train_test_split(
    X_idx,
    train_size=TRAIN_SIZE,
    random_state=SEED,
    stratify=y_all
)

neg_tr, pos_tr, n_tr = count_labels(idx_train)
neg_te, pos_te, n_te = count_labels(idx_test)
neg_all, pos_all, n_all = count_labels(X_idx)

df_split = pd.DataFrame([
    {"Subset": "Keseluruhan Data", "Jumlah Negatif": neg_all, "Jumlah Positif": pos_all, "Total": n_all, "Proporsi": 1.00},
    {"Subset": "Data Latih",       "Jumlah Negatif": neg_tr,  "Jumlah Positif": pos_tr,  "Total": n_tr,  "Proporsi": n_tr / n_all},
    {"Subset": "Data Uji",         "Jumlah Negatif": neg_te,  "Jumlah Positif": pos_te,  "Total": n_te,  "Proporsi": n_te / n_all},
])

display(df_split)

# %% Cell 78
df_split_plot = df_split.melt(
    id_vars="Subset",
    value_vars=["Jumlah Negatif", "Jumlah Positif"],
    var_name="Sentimen",
    value_name="Jumlah"
)

df_split_plot["Sentimen"] = df_split_plot["Sentimen"].replace({
    "Jumlah Negatif": "Negatif",
    "Jumlah Positif": "Positif"
})

plt.figure(figsize=(8, 4.5))
sns.barplot(
    data=df_split_plot,
    x="Subset",
    y="Jumlah",
    hue="Sentimen"
)
plt.title("Distribusi Sentimen pada Data Keseluruhan, Latih, dan Uji")
plt.xlabel("Subset Data")
plt.ylabel("Jumlah")
plt.tight_layout()
plt.show()

# %% Cell 79
def make_loaders(tr_indices, te_indices):
    loader_kwargs = dict(batch_size=BATCH, num_workers=0, pin_memory=PIN_MEMORY)
    train_loader = DataLoader([all_graphs[int(i)] for i in tr_indices], shuffle=True,  **loader_kwargs)
    test_loader  = DataLoader([all_graphs[int(i)] for i in te_indices], shuffle=False, **loader_kwargs)
    return train_loader, test_loader

def build_loss(y_train, label_smoothing=0.0):
    if USE_CLASS_WEIGHT:
        counts = np.bincount(y_train, minlength=2).astype(np.float32)
        counts = np.maximum(counts, 1.0)
        inv = counts.sum() / counts
        weights = inv / inv.mean()
        weights_t = torch.tensor(weights, dtype=torch.float32, device=DEVICE)
        return nn.CrossEntropyLoss(weight=weights_t, label_smoothing=label_smoothing)
    return nn.CrossEntropyLoss(label_smoothing=label_smoothing)

amp_device = "cuda" if torch.cuda.is_available() else "cpu"
use_amp = bool(AMP_ENABLED and amp_device == "cuda")

@torch.no_grad()
def init_lgm_global_bank_from_train(model, train_indices):
    sent_x = []
    asp_x = []
    y_lab = []
    for idx in train_indices:
        g = all_graphs[int(idx)]
        sent_x.append(g["sentence"].x.squeeze(0))
        if g["aspect"].x.numel() > 0:
            asp_x.append(g["aspect"].x.mean(dim=0))
        y_lab.append(int(g["sentence"].y.item()))

    sent_x = torch.stack(sent_x).to(DEVICE)
    asp_x = torch.stack(asp_x).to(DEVICE) if len(asp_x) > 0 else sent_x.clone()
    y_lab = torch.tensor(y_lab, device=DEVICE)

    hs = F.gelu(model.proj_sentence(sent_x))
    ha = F.gelu(model.proj_aspect(asp_x))

    overall_s = hs.mean(dim=0)
    pos_s = hs[y_lab == 1].mean(dim=0) if int((y_lab == 1).sum().item()) > 0 else overall_s
    neg_s = hs[y_lab == 0].mean(dim=0) if int((y_lab == 0).sum().item()) > 0 else overall_s

    overall_a = ha.mean(dim=0)
    pos_a = ha[y_lab == 1].mean(dim=0) if int((y_lab == 1).sum().item()) > 0 else overall_a
    neg_a = ha[y_lab == 0].mean(dim=0) if int((y_lab == 0).sum().item()) > 0 else overall_a

    contrast_s = pos_s - neg_s
    contrast_a = pos_a - neg_a
    mix_pos = 0.5 * (pos_s + pos_a)
    mix_neg = 0.5 * (neg_s + neg_a)
    overall_mix = 0.5 * (overall_s + overall_a)

    seeds = [
        overall_s, pos_s, neg_s,
        overall_a, pos_a, neg_a,
        contrast_s, contrast_a,
        mix_pos, mix_neg, overall_mix,
    ]
    bank = torch.stack(seeds[: model.K_global], dim=0)
    if bank.size(0) < model.K_global:
        pad = overall_mix.unsqueeze(0).repeat(model.K_global - bank.size(0), 1)
        bank = torch.cat([bank, pad], dim=0)

    bank = model.mem_ln(bank)
    model.global_bank.data.copy_(bank)

def average_top_states(scored_states, topk=1):
    topk = max(1, int(topk))
    states = [s for _, s in sorted(scored_states, key=lambda z: z[0])[:topk]]
    avg_state = {}
    for key in states[0].keys():
        avg_state[key] = sum(st[key] for st in states) / float(len(states))
    return avg_state

def train_one_epoch(model, loader, optimizer, criterion, scaler):
    model.train()
    total = 0.0
    for batch in loader:
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(amp_device, enabled=use_amp):
            logits = model(batch)
            y = batch["sentence"].y.to(DEVICE)
            loss = criterion(logits, y)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP_NORM)
        scaler.step(optimizer)
        scaler.update()
        total += float(loss.item())
    return total / max(1, len(loader))

@torch.inference_mode()
def collect_probs(model, loader):
    model.eval()
    ys, prob_pos = [], []
    for batch in loader:
        with torch.amp.autocast(amp_device, enabled=use_amp):
            logits = model(batch)
            prob = torch.softmax(logits, dim=1)[:, 1]
        ys.append(batch["sentence"].y.cpu().numpy())
        prob_pos.append(prob.cpu().numpy())
    ys = np.concatenate(ys)
    prob_pos = np.concatenate(prob_pos)
    return ys, prob_pos

def metrics_from_probs(y_true, y_prob, threshold=0.5):
    y_pred = (y_prob >= threshold).astype(int)
    acc = accuracy_score(y_true, y_pred)
    f1m = f1_score(y_true, y_pred, average="macro")
    return {
        "threshold": float(threshold),
        "acc": float(acc),
        "f1": float(f1m),
        "score": float(0.45 * acc + 0.55 * f1m),
        "y_pred": y_pred
    }

def run_single_holdout_experiment(
    model_name,
    variant_name,
    model_builder,
    train_indices,
    test_indices,
    lr,
    wd,
    epochs,
    sched_patience,
    label_smoothing=0.0,
    prepare_model=None,
    checkpoint_avg_topk=1
):
    train_loader, test_loader = make_loaders(train_indices, test_indices)
    y_train = y_all[np.array(train_indices)]

    model = model_builder().to(DEVICE)
    if prepare_model is not None:
        prepare_model(model, train_indices)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    criterion = build_loss(y_train, label_smoothing=label_smoothing)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", patience=sched_patience, factor=SCHED_FACTOR
    )
    scaler = torch.amp.GradScaler(amp_device, enabled=use_amp)

    best_epoch = 0
    best_train_loss = float("inf")
    best_monitor_loss = float("inf")
    smooth_loss = None
    no_improve = 0
    stop_epoch = epochs
    stopped_early = False

    epoch_rows = []
    scored_states = []

    for epoch in range(1, epochs + 1):
        t_ep = time.time()
        loss = train_one_epoch(model, train_loader, optimizer, criterion, scaler)
        smooth_loss = loss if smooth_loss is None else (EMA_LOSS_BETA * smooth_loss + (1.0 - EMA_LOSS_BETA) * loss)
        scheduler.step(smooth_loss)
        lr_now = optimizer.param_groups[0]["lr"]

        improved = smooth_loss < (best_monitor_loss - EARLY_STOP_MIN_DELTA)
        is_best_raw = loss < best_train_loss
        marker = " <- BEST-MONITOR" if improved else ""

        print(
            f"{model_name} | {variant_name} | epoch={epoch:02d} | "
            f"time={time.time() - t_ep:.1f}s | lr={lr_now:.2e} | "
            f"train_loss={loss:.4f} | monitor_loss={smooth_loss:.4f}{marker}"
        )

        epoch_rows.append({
            "Model": model_name,
            "Varian": variant_name,
            "Epoch": epoch,
            "Train Loss": float(loss),
            "Monitor Loss": float(smooth_loss),
            "Threshold": float(FIXED_THRESHOLD),
            "Learning Rate": float(lr_now),
            "Best Epoch Flag": bool(improved)
        })

        state_now = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        scored_states.append((float(smooth_loss), state_now))

        if is_best_raw:
            best_train_loss = float(loss)

        if improved:
            best_monitor_loss = float(smooth_loss)
            best_epoch = epoch
            no_improve = 0
        else:
            if EARLY_STOP_ENABLED and epoch >= EARLY_STOP_MIN_EPOCHS:
                no_improve += 1

        if EARLY_STOP_ENABLED and epoch >= EARLY_STOP_MIN_EPOCHS and no_improve >= EARLY_STOP_PATIENCE:
            stopped_early = True
            stop_epoch = epoch
            print(f"{model_name} | {variant_name} | early stop pada epoch={epoch:02d}")
            break

    avg_state = average_top_states(scored_states, topk=checkpoint_avg_topk)
    model.load_state_dict(avg_state)
    y_test, p_test = collect_probs(model, test_loader)
    test_stats = metrics_from_probs(y_test, p_test, threshold=FIXED_THRESHOLD)

    result_row = {
        "Model": model_name,
        "Varian": variant_name,
        "Best Epoch": int(best_epoch),
        "Epoch Dijalankan": int(stop_epoch),
        "Early Stop": bool(stopped_early),
        "Train Loss Terbaik": float(best_train_loss),
        "Monitor Loss Terbaik": float(best_monitor_loss),
        "Threshold": float(FIXED_THRESHOLD),
        "Test Accuracy": float(test_stats["acc"]),
        "Test Macro-F1": float(test_stats["f1"]),
        "Test Combined": float(test_stats["score"])
    }

    detail = {
        "y_true": y_test,
        "y_pred": test_stats["y_pred"],
        "y_prob": p_test,
        "threshold": FIXED_THRESHOLD,
        "classification_report": classification_report(
            y_test,
            test_stats["y_pred"],
            labels=[0, 1],
            target_names=["Negatif", "Positif"],
            digits=4
        ),
        "confusion_matrix": confusion_matrix(y_test, test_stats["y_pred"], labels=[0, 1]),
        "epoch_history": pd.DataFrame(epoch_rows)
    }
    return result_row, detail

def run_experiment_grid(model_name, variants, builder_fn, prepare_model=None):
    rows = []
    details = {}
    epoch_histories = []
    for cfg in variants:
        print("\n" + "=" * 80)
        print(f"Menjalankan {model_name} - {cfg['Varian']}")
        row, detail = run_single_holdout_experiment(
            model_name=model_name,
            variant_name=cfg["Varian"],
            model_builder=lambda cfg=cfg: builder_fn(cfg),
            train_indices=idx_train,
            test_indices=idx_test,
            lr=cfg["lr"],
            wd=cfg["wd"],
            epochs=cfg["epochs"],
            sched_patience=cfg["sched_patience"],
            label_smoothing=cfg.get("label_smoothing", 0.0),
            prepare_model=prepare_model,
            checkpoint_avg_topk=cfg.get("checkpoint_avg_topk", 1),
        )
        rows.append(row)
        details[cfg["Varian"]] = detail
        epoch_histories.append(detail["epoch_history"])

    df_res = pd.DataFrame(rows).sort_values(
        by=["Test Combined", "Test Macro-F1", "Test Accuracy"],
        ascending=False
    ).reset_index(drop=True)
    df_epoch = pd.concat(epoch_histories, ignore_index=True) if len(epoch_histories) > 0 else pd.DataFrame()
    return {"df_results": df_res, "details": details, "epoch_history": df_epoch}

def build_lgm_from_cfg(cfg):
    return LGM_HGNN(
        in_dim=BERT_DIM,
        dim=cfg["dim"],
        K_layers=cfg["K_layers"],
        K_local=cfg["K_local"],
        K_global=cfg["K_global"],
        T=cfg["T"],
        dropout=cfg["dropout"],
        global_alpha=cfg["global_alpha"]
    )

def build_bh_from_cfg(cfg):
    return IndoBERT_HGNN(
        in_dim=BERT_DIM,
        dim=cfg["dim"],
        K_layers=cfg["K_layers"],
        dropout=cfg["dropout"]
    )

def cm_to_df(cm):
    return pd.DataFrame(
        cm.T,
        index=["Prediksi = Negatif", "Prediksi = Positif"],
        columns=["Asli = Negatif", "Asli = Positif"]
    )

# %% Cell 80
sample_batch = next(iter(DataLoader([all_graphs[int(idx_train[0])]], batch_size=1)))
sample_lgm = LGM_HGNN(
    in_dim=BERT_DIM,
    dim=LGM_VARIANTS[0]["dim"],
    K_layers=LGM_VARIANTS[0]["K_layers"],
    K_local=LGM_VARIANTS[0]["K_local"],
    K_global=LGM_VARIANTS[0]["K_global"],
    T=LGM_VARIANTS[0]["T"],
    dropout=LGM_VARIANTS[0]["dropout"],
    global_alpha=LGM_VARIANTS[0]["global_alpha"]
).to(DEVICE)

with torch.no_grad():
    init_lgm_global_bank_from_train(sample_lgm, idx_train)
    logits_preview = sample_lgm(sample_batch)
    prob_preview = torch.softmax(logits_preview, dim=1).cpu().numpy().ravel().tolist()

df_model_preview = pd.DataFrame([
    {"Komponen": "Jumlah word nodes", "Nilai": int(sample_batch['word'].x.size(0))},
    {"Komponen": "Jumlah aspect nodes", "Nilai": int(sample_batch['aspect'].x.size(0))},
    {"Komponen": "Jumlah sentence nodes", "Nilai": int(sample_batch['sentence'].x.size(0))},
    {"Komponen": "Dimensi fitur word node", "Nilai": int(sample_batch['word'].x.size(1))},
    {"Komponen": "Dimensi hidden LGM", "Nilai": int(LGM_VARIANTS[0]['dim'])},
    {"Komponen": "Shape logits keluaran", "Nilai": str(tuple(logits_preview.shape))},
    {"Komponen": "Probabilitas [Negatif, Positif]", "Nilai": str([round(float(v), 4) for v in prob_preview])},
])

display(df_model_preview)

# %% Cell 81
df_params_lgm = pd.DataFrame(LGM_VARIANTS)
df_params_lgm.insert(0, "Model", "LGM-HGNN")
df_params_lgm["Backbone"] = BERT_NAME
df_params_lgm["Input Encoder"] = "[CLS] review [SEP] ringkasan_aspek [SEP]"

df_params_bh = pd.DataFrame(BH_VARIANTS)
df_params_bh.insert(0, "Model", "IndoBERT-HGNN")
df_params_bh["Backbone"] = BERT_NAME
df_params_bh["Input Encoder"] = "[CLS] review [SEP] ringkasan_aspek [SEP]"

df_params_cls = pd.DataFrame(CLS_VARIANTS)
df_params_cls.insert(0, "Model", "IndoBERT")
df_params_cls["Backbone"] = BERT_NAME
df_params_cls["Input Encoder"] = "[CLS] review [SEP] ringkasan_aspek [SEP] + klasifier sederhana tanpa graf"

df_params_all = pd.concat([df_params_lgm, df_params_bh, df_params_cls], ignore_index=True)
display(df_params_all)

# %% Cell 82
lgm_holdout = run_experiment_grid(
    model_name="LGM-HGNN",
    variants=LGM_VARIANTS,
    builder_fn=build_lgm_from_cfg,
    prepare_model=init_lgm_global_bank_from_train
)

display(lgm_holdout["df_results"])

# %% Cell 83
bh_holdout = run_experiment_grid(
    model_name="IndoBERT-HGNN",
    variants=BH_VARIANTS,
    builder_fn=build_bh_from_cfg,
    prepare_model=None
)

display(bh_holdout["df_results"])

# %% Cell 84
cls_holdout = run_experiment_grid(
    model_name="IndoBERT",
    variants=CLS_VARIANTS,
    builder_fn=build_cls_from_cfg,
    prepare_model=None
)

display(cls_holdout["df_results"])

# %% Cell 85
lgm_best_row = lgm_holdout["df_results"].iloc[0].to_dict()
bh_best_row  = bh_holdout["df_results"].iloc[0].to_dict()
cls_best_row = cls_holdout["df_results"].iloc[0].to_dict()

lgm_best_detail = lgm_holdout["details"][lgm_best_row["Varian"]]
bh_best_detail  = bh_holdout["details"][bh_best_row["Varian"]]
cls_best_detail = cls_holdout["details"][cls_best_row["Varian"]]

df_best_models = pd.DataFrame([lgm_best_row, bh_best_row, cls_best_row])
display(df_best_models)

df_lgm_cm = cm_to_df(lgm_best_detail["confusion_matrix"])
df_bh_cm  = cm_to_df(bh_best_detail["confusion_matrix"])
df_cls_cm = cm_to_df(cls_best_detail["confusion_matrix"])

fig, axes = plt.subplots(1, 3, figsize=(17, 5))
sns.heatmap(df_lgm_cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=axes[0])
axes[0].set_title(f"Confusion Matrix - {lgm_best_row['Varian']}")
sns.heatmap(df_bh_cm, annot=True, fmt="d", cmap="Purples", cbar=False, ax=axes[1])
axes[1].set_title(f"Confusion Matrix - {bh_best_row['Varian']}")
sns.heatmap(df_cls_cm, annot=True, fmt="d", cmap="Greens", cbar=False, ax=axes[2])
axes[2].set_title(f"Confusion Matrix - {cls_best_row['Varian']}")
plt.tight_layout()
plt.show()

print("\n===== Classification Report Model Terbaik - LGM-HGNN =====")
print(lgm_best_detail["classification_report"])
print("\n===== Classification Report Model Terbaik - IndoBERT-HGNN =====")
print(bh_best_detail["classification_report"])
print("\n===== Classification Report Model Terbaik - IndoBERT =====")
print(cls_best_detail["classification_report"])

df_pred_lgm = pd.DataFrame({
    "row_id": idx_test,
    "review": df_model.iloc[idx_test]["review"].astype(str).tolist(),
    "rating_asli": df_model.iloc[idx_test]["rating"].astype(str).tolist(),
    "prob_positif": lgm_best_detail["y_prob"],
    "prediksi_label": np.where(lgm_best_detail["y_pred"] == 1, "Positif", "Negatif")
})

df_pred_bh = pd.DataFrame({
    "row_id": idx_test,
    "review": df_model.iloc[idx_test]["review"].astype(str).tolist(),
    "rating_asli": df_model.iloc[idx_test]["rating"].astype(str).tolist(),
    "prob_positif": bh_best_detail["y_prob"],
    "prediksi_label": np.where(bh_best_detail["y_pred"] == 1, "Positif", "Negatif")
})

df_pred_cls = pd.DataFrame({
    "row_id": idx_test,
    "review": df_model.iloc[idx_test]["review"].astype(str).tolist(),
    "rating_asli": df_model.iloc[idx_test]["rating"].astype(str).tolist(),
    "prob_positif": cls_best_detail["y_prob"],
    "prediksi_label": np.where(cls_best_detail["y_pred"] == 1, "Positif", "Negatif")
})

# %% Cell 86
df_compare_final = pd.DataFrame([
    {
        "Model": "LGM-HGNN",
        "Varian Terbaik": lgm_best_row["Varian"],
        "Best Epoch": int(lgm_best_row["Best Epoch"]),
        "Train Loss Terbaik": float(lgm_best_row["Train Loss Terbaik"]),
        "Threshold": float(lgm_best_row["Threshold"]),
        "Akurasi Uji": float(lgm_best_row["Test Accuracy"]),
        "Macro-F1 Uji": float(lgm_best_row["Test Macro-F1"])
    },
    {
        "Model": "IndoBERT-HGNN",
        "Varian Terbaik": bh_best_row["Varian"],
        "Best Epoch": int(bh_best_row["Best Epoch"]),
        "Train Loss Terbaik": float(bh_best_row["Train Loss Terbaik"]),
        "Threshold": float(bh_best_row["Threshold"]),
        "Akurasi Uji": float(bh_best_row["Test Accuracy"]),
        "Macro-F1 Uji": float(bh_best_row["Test Macro-F1"])
    },
    {
        "Model": "IndoBERT",
        "Varian Terbaik": cls_best_row["Varian"],
        "Best Epoch": int(cls_best_row["Best Epoch"]),
        "Train Loss Terbaik": float(cls_best_row["Train Loss Terbaik"]),
        "Threshold": float(cls_best_row["Threshold"]),
        "Akurasi Uji": float(cls_best_row["Test Accuracy"]),
        "Macro-F1 Uji": float(cls_best_row["Test Macro-F1"])
    }
])

display(df_compare_final)

plt.figure(figsize=(8, 4))
metric_plot = df_compare_final.set_index("Model")[["Akurasi Uji", "Macro-F1 Uji"]]
metric_plot.plot(kind="bar", rot=0)
plt.title("Perbandingan Akurasi dan Macro-F1 pada Data Uji")
plt.ylabel("Nilai")
plt.ylim(0, 1)
plt.tight_layout()
plt.show()

print("\nUrutan performa berdasarkan tabel di atas:")
display(df_compare_final.sort_values(["Macro-F1 Uji", "Akurasi Uji"], ascending=False).reset_index(drop=True))
