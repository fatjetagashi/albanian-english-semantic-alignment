# Cross-Lingual Word Embeddings for Albanian-English Semantic Alignment

<table>
  <tr>
    <td width="150" align="center" valign="middle">
      <img src="docs/images/logo.png" alt="Logo e Universitetit të Prishtinës" width="135" />
    </td>
    <td valign="top">
      <p><strong>Universiteti i Prishtinës “Hasan Prishtina”</strong></p>
      <p>Fakulteti i Inxhinierisë Elektrike dhe Kompjuterike</p>
      <p>Inxhinieri Kompjuterike dhe Softuerike – Programi Master, Semestri III</p>
      <p><strong>Projekti nga lënda:</strong> Natural Language Processing (NLP)</p>
      <p><strong>Viti akademik:</strong> 2026/27</p>
      <p><strong>Profesor:</strong> Prof. Asst. Dr. Mërgim H. Hoti</p>
      <p><strong>Asistent:</strong> MSc. Blend Berisha</p>
      <p><strong>Studentët:</strong></p>
      <ul>
        <li>Diellza Përvetica</li>
        <li>Fatjeta Gashi</li>
      </ul>
    </td>
  </tr>
</table>

---

## Përmbajtja

1. [Përmbledhje e projektit](#përmbledhje-e-projektit)
2. [Qëllimi i punimit](#qëllimi-i-punimit)
3. [Demonstrimi i projektit](#demonstrimi-i-projektit)
4. [Struktura e repository-t](#struktura-e-repository-t)
5. [01 Përgatitja e modelit](#01-përgatitja-e-modelit)
   - [Burimet e të dhënave](#burimet-e-të-dhënave)
   - [Përshkrimi i dataset-eve hyrëse](#përshkrimi-i-dataset-eve-hyrëse)
   - [Topologjia e pipeline-it](#topologjia-e-pipeline-it)
   - [Përshkrimi i detajuar i çdo skripte](#përshkrimi-i-detajuar-i-çdo-skripte)
   - [Artefaktet dhe output-et e krijuara](#artefaktet-dhe-output-et-e-krijuara)
   - [Teknikat e zbatuara dhe lidhja me lëndën](#teknikat-e-zbatuara-dhe-lidhja-me-lëndën)
   - [Ekzekutimi i projektit](#ekzekutimi-i-projektit)
   - [Rezultati final i përgatitjes](#rezultati-final-i-përgatitjes)
6. [02 Modelimi dhe analiza](#02-modelimi-dhe-analiza)
   - [Qasja e përgjithshme](#qasja-e-përgjithshme)
   - [Procrustes për përafrimin e embeddings](#procrustes-për-përafrimin-e-embeddings)
   - [Cosine dhe CSLS për renditjen e kandidatëve](#cosine-dhe-csls-për-renditjen-e-kandidatëve)
   - [RCSLS për mësimin e hartëzimit](#rcsls-për-mësimin-e-hartëzimit)
   - [Ndikimi i madhësisë së fjalorit të trajnimit](#ndikimi-i-madhësisë-së-fjalorit-të-trajnimit)
   - [Eksperimenti me self-learning](#eksperimenti-me-self-learning)
   - [Metrikat e vlerësimit](#metrikat-e-vlerësimit)
   - [Krahasimi i harmonizuar i metodave](#krahasimi-i-harmonizuar-i-metodave)
   - [Ekzekutimi i fazës së dytë](#ekzekutimi-i-fazës-së-dytë)
   - [Artefaktet e krijuara nga modelet](#artefaktet-e-krijuara-nga-modelet)
   - [Vizualizimet e fazës së dytë](#vizualizimet-e-fazës-së-dytë)
7. [03 Rievaluimi dhe përmirësimi i modelit](#03-rievaluimi-dhe-përmirësimi-i-modelit)
   - [Rrjedha metodologjike e fazës së tretë](#rrjedha-metodologjike-e-fazës-së-tretë)
   - [Pika fillestare e fazës së tretë](#pika-fillestare-e-fazës-së-tretë)
   - [Qendërzimi i vektorëve](#qendërzimi-i-vektorëve)
   - [Bonusi i shkrimit identik](#bonusi-i-shkrimit-identik)
   - [Tabela e kandidatëve të testuar](#tabela-e-kandidatëve-të-testuar)
   - [Krahasimi para dhe pas përmirësimit](#krahasimi-para-dhe-pas-përmirësimit)
   - [Analiza e gabimeve dhe e shkrimit identik](#analiza-e-gabimeve-dhe-e-shkrimit-identik)
   - [Mbulimi dhe kufizimet e vlerësimit](#mbulimi-dhe-kufizimet-e-vlerësimit)
   - [Ekzekutimi dhe riprodhueshmëria e fazës së tretë](#ekzekutimi-dhe-riprodhueshmëria-e-fazës-së-tretë)
   - [Artefaktet e fazës së tretë](#artefaktet-e-fazës-së-tretë)
   - [Vizualizimi i fazës së tretë](#vizualizimi-i-fazës-së-tretë)
   - [Kush përfiton dhe si?](#kush-përfiton-dhe-si)
8. [Konkluzione](#konkluzione)
9. [Perspektiva të ardhshme dhe rekomandime](#perspektiva-të-ardhshme-dhe-rekomandime)
10. [Anëtarët e grupit](#anëtarët-e-grupit)
11. [Acknowledgments](#acknowledgments)
12. [Dokumentimi dhe referencat](#dokumentimi-dhe-referencat)

---

## Përmbledhje e projektit

Ky projekt studion përafrimin semantik ndërmjet fjalëve shqipe dhe anglisht duke përdorur **cross-lingual word embeddings**. Nisemi nga dy grupe vektorësh fastText, të trajnuar veçmas për secilën gjuhë, dhe mësojmë një hartëzim që e vendos vektorin shqip në hapësirën anglisht.

Detyra konkrete është **bilingual lexicon induction**: për një fjalë shqipe, sistemi kërkon dhe rendit përkthime të mundshme në anglisht. Për shembull, për `aeroport`, kandidati i parë i modelit është `airport`.

Puna është organizuar në tri faza:

1. **Përgatitja e modelit:** shkarkimi i burimeve zyrtare, kontrolli i fjalorëve, normalizimi i tokenëve dhe përgatitja e çifteve shqip–anglisht.
2. **Modelimi dhe analiza:** krahasimi i Procrustes dhe RCSLS, renditja me cosine dhe CSLS, si dhe analiza e madhësisë së fjalorit të trajnimit dhe e self-learning.
3. **Rievaluimi dhe përmirësimi:** testimi i qendërzimit dhe i një bonusi për shkrimin identik, zgjedhja në validation dhe vlerësimi i konfigurimit final.

Metoda bazë RCSLS + CSLS arrin **44.28% P@1**. Me bonusin e zgjedhur në validation, sistemi final arrin **62.67% P@1** dhe **79.43% P@5** në 1,468 fjalë testuese, duke kërkuar mes 99,982 kandidatëve anglisht. Raportojmë të dy rezultatet, sepse fitimi shtesë vjen nga sinjali i shkrimit identik, ndërsa hartëzimi i embeddings mbetet i njëjtë.

---

## Qëllimi i punimit

Qëllimi kryesor është të mësohet lidhja ndërmjet dy hapësirave të vektorëve dhe të matet sa mirë kjo lidhje ndihmon në gjetjen e përkthimeve për fjalë shqipe që nuk janë përdorur si çifte të etiketuara gjatë trajnimit.

Objektivat e projektit janë:

- të përdoren embeddings reale dhe një fjalor dygjuhësh publik;
- të normalizohen të dhënat pa humbur dallimet e karaktereve `ë` dhe `ç`;
- të mësohet një hartëzim Procrustes dhe të krahasohet me RCSLS;
- të matet ndikimi i cosine dhe CSLS në renditjen e kandidatëve;
- të analizohet efekti i numrit të çifteve të trajnimit;
- të zgjidhen konfigurimet sipas validation MRR;
- të vlerësohen rezultatet me P@1, P@5 dhe MRR;
- të ruhen parashikimet për secilën fjalë dhe të shpjegohen përmirësimet e gabimet;
- të ofrohet një komandë e thjeshtë për demonstrimin e modelit të ruajtur.

Tema mbetet **Cross-Lingual Word Embeddings for Albanian-English Semantic Alignment**. Vlerësimi është në nivel fjale: sistemi merr një token shqip dhe kthen kandidatë anglisht.

---

## Demonstrimi i projektit

Modeli demonstrohet përmes `scripts/translate.py`. Pasi të jetë kryer trajnimi dhe të ekzistojë `models/selected_model.npz`, nga rrënja e projektit ekzekutohet:

```powershell
python -m scripts.translate aeroport acidi mishi altlink
```

Shembull i daljes së modelit final:

```text
aeroport: airport, airliner, airliners, heathrow, airports
acidi: acid, nitric, ammonium, capsaicin, arsenate
mishi: flesh, meat, roti, eaten, roasted
altlink: altlink, ustring, uri, alt, /sandbox
```

Për çdo fjalë shfaqen pesë kandidatët me rezultat më të lartë. Shkrimet si `ACID` dhe `acid` normalizohen në të njëjtën formë. Kur fjala nuk ka vektor në fjalorin shqip të mbajtur, komanda e raporton si jashtë fjalorit.

Shembulli `altlink` ilustron ndikimin e bonusit: në RCSLS + CSLS ishte në vendin e gjashtë, ndërsa me bonus del i pari. Ky është token teknik i benchmark-ut. Rastet e tilla numërohen në vlerësim krahas fjalëve të zakonshme dhe shpjegohen në analizën e rezultateve.

![Krahasimi i sistemit bazë me konfigurimin final](docs/report/figures/improvement_comparison.png)

Figura krahason të njëjtin hartëzim RCSLS me dhe pa bonusin e shkrimit identik. Detajet e zgjedhjes së konfigurimit jepen te faza e tretë.

---

## Struktura e repository-t

Struktura më poshtë përmbledh kodin, rezultatet dhe dokumentimin. Folderët `data/raw/`, `data/processed/` dhe `models/` krijohen lokalisht gjatë ekzekutimit dhe përjashtohen nga Git për shkak të madhësisë së të dhënave dhe natyrës së artefakteve të gjeneruara.

```text
ALBANIAN-ENGLISH-SEMANTIC-ALIGNMENT/
│
├── README.md
├── requirements.txt
├── requirements-dev.txt
├── pytest.ini
│
├── src/
│   ├── text.py
│   ├── embedding_loader.py
│   ├── dictionary_loader.py
│   ├── preprocessing.py
│   ├── alignment.py
│   ├── evaluation.py
│   ├── rcsls.py
│   ├── refinement.py
│   ├── experiments.py
│   └── uncertainty.py
│
├── scripts/
│   ├── download_data.py
│   ├── inspect_data.py
│   ├── prepare_data.py
│   ├── reproduce.py
│   ├── translate.py
│   ├── analyze_predictions.py
│   ├── plot_results.py
│   ├── improve_alignment.py
│   ├── procrustes_csls/
│   │   ├── run_alignment.py
│   │   ├── compare_retrieval_methods.py
│   │   └── compare_training_sizes.py
│   ├── rcsls/
│   │   └── compare_rcsls.py
│   └── muse_self_learning/
│       └── compare_refinement.py
│
├── data/
│   ├── README.md
│   ├── raw/                         # Shkarkohet lokalisht
│   └── processed/                   # Gjenerohet lokalisht
│
├── models/                          # Gjenerohet lokalisht
│   ├── orthogonal_mapping.npy
│   ├── rcsls_mapping.npy
│   └── selected_model.npz
│
├── results/
│   ├── data_manifest.json
│   ├── data_preparation_summary.json
│   ├── preprocessing_summary.json
│   ├── alignment_summary.json
│   ├── retrieval_method_comparison.json
│   ├── rcsls_comparison.json
│   ├── rcsls_comparison_queries.csv
│   ├── training_size_comparison.csv
│   ├── training_size_comparison.json
│   ├── training_size_seeds.csv
│   ├── refinement_comparison.json
│   ├── query_analysis.json
│   ├── improvement_comparison.json
│   └── improvement_comparison_queries.csv
│
├── docs/
│   ├── methodology.md
│   ├── results.md
│   ├── guide_sq.md
│   ├── images/
│   │   └── logo.png
│   └── report/
│       ├── Cross_Lingual_Embeddings_Albanian_English_IEEE.docx
│       ├── Cross_Lingual_Embeddings_Albanian_English_IEEE.pdf
│       └── figures/
│           ├── paired_gains.png
│           ├── training_size_comparison.png
│           └── improvement_comparison.png
│
└── tests/
    └── test_*.py
```

---

## 01 Përgatitja e modelit

### Burimet e të dhënave

#### 1. fastText për gjuhën shqipe dhe angleze

Përdorim vektorët zyrtarë fastText të trajnuar mbi Wikipedia. Çdo rresht përmban një token dhe **300 koordinata numerike**. Dy hapësirat janë trajnuar veçmas; për t'i krahasuar ndërmjet gjuhëve duhet të mësohet hartëzimi.

Shkarkohen vetëm 100,000 rreshtat e parë, të renditur sipas frekuencës, për secilën gjuhë. Kjo e mban eksperimentin të ekzekutueshëm në kompjuter personal, pa shkarkuar të gjithë skedarin anglisht prej rreth 6.6 GB.

#### 2. Fjalorët dygjuhësh MUSE

MUSE ofron çiftet shqip–anglisht për train dhe test. Një fjalë shqipe mund të ketë disa përkthime të listuara. Emrat `0-5000` dhe `5000-6500` i referohen brezave të frekuencës së fjalëve burimore, jo numrit të rreshtave.

| Burimi | Përdorimi | Lidhja zyrtare |
|---|---|---|
| fastText shqip | Vektorët burimorë | [`wiki.sq.vec`](https://dl.fbaipublicfiles.com/fasttext/vectors-wiki/wiki.sq.vec) |
| fastText anglisht | Vektorët dhe kandidatët e kërkimit | [`wiki.en.vec`](https://dl.fbaipublicfiles.com/fasttext/vectors-wiki/wiki.en.vec) |
| MUSE train | Çiftet e etiketuara për trajnim | [`sq-en.0-5000.txt`](https://dl.fbaipublicfiles.com/arrival/dictionaries/sq-en.0-5000.txt) |
| MUSE test | Fjalët për vlerësimin final | [`sq-en.5000-6500.txt`](https://dl.fbaipublicfiles.com/arrival/dictionaries/sq-en.5000-6500.txt) |

### Përshkrimi i dataset-eve hyrëse

| Skedari lokal | Përmbajtja | Madhësia |
|---|---|---:|
| `data/raw/wiki.sq.100000.vec` | 100,000 rreshta vektorësh shqip | 262,007,573 bytes |
| `data/raw/wiki.en.100000.vec` | 100,000 rreshta vektorësh anglisht | 261,485,723 bytes |
| `data/raw/sq-en.0-5000.txt` | 6,944 çifte unike train | 106,946 bytes |
| `data/raw/sq-en.5000-6500.txt` | 1,931 çifte unike test | 31,420 bytes |

Pas normalizimit të tokenëve mbeten **99,863 fjalë shqipe** dhe **99,982 fjalë anglisht**. Përplasjet e krijuara nga normalizimi ruajnë vektorin e parë të hasur në renditjen e burimit.

| Njësia | Fillimisht | Pas filtrimit | Mbulimi |
|---|---:|---:|---:|
| Çifte train | 6,944 | 6,838 | 98.47% |
| Fjalë burimore train | 4,998 | 4,937 | 98.78% |
| Çifte test | 1,931 | 1,890 | 97.88% |
| Fjalë burimore test | 1,500 | 1,468 | 97.87% |

Përjashtimet vijnë nga fjalët anglisht që nuk gjenden në subset-in e mbajtur. Nuk mungojnë vektorë shqip për këto çifte. Te 32 fjalët testuese të përjashtuara, asnjë nga përkthimet e listuara nuk mbetet në fjalorin anglisht.

### Topologjia e pipeline-it

```mermaid
flowchart TD
    A[fastText shqip dhe anglisht] --> C[Normalizimi dhe kontrolli i mbulimit]
    B[Fjalorët MUSE train dhe test] --> C
    C --> D[Ndarja e train në fitting dhe validation]
    D --> E[Procrustes dhe RCSLS]
    E --> F[Cosine dhe CSLS]
    F --> G[Krahasimi i konfigurimeve në validation]
    G --> H[Ritrajnimi me gjithë train]
    H --> I[Vlerësimi në test dhe ruajtja e rezultateve]
    I --> J[Modeli final dhe komanda e përkthimit]
```

Në fazën e tretë, krahasimet në validation përfshijnë edhe qendërzimin dhe bonusin e shkrimit identik. Përmbledhjet e fazave të mëparshme ruhen për të dalluar efektin e secilit ndryshim.

### Përshkrimi i detajuar i çdo skripte

#### `scripts/download_data.py`

Shkarkon fjalorët MUSE dhe, me opsionin `--include-embeddings`, lexon në rrjedhë 100,000 vektorët e parë për gjuhë. Shkarkimi shkruhet fillimisht në një skedar `.part` dhe riemërtohet pas përfundimit të suksesshëm. Burimet ekzistuese ruhen, përveç nëse kërkohet `--force`.

```powershell
python -m scripts.download_data --include-embeddings
```

#### `scripts/inspect_data.py`

Kontrollon dimensionin e vektorëve, mbulimin e çifteve dhe fjalëve burimore, mungesat sipas gjuhës dhe mbivendosjen e train me test. Rezultati ruhet te `data/processed/data_summary.json`.

```powershell
python -m scripts.inspect_data
```

#### `scripts/prepare_data.py`

Përgatit matricat e trajnimit dhe grupet e përgjigjeve testuese. Çiftet pa vektor në njërën gjuhë filtrohen. Të gjitha përgjigjet e vlefshme të një fjale shqipe grupohen, në mënyrë që një përkthim alternativ i listuar të mos numërohet gabim.

```powershell
python -m scripts.prepare_data
```

#### Modulet ndihmëse të përgatitjes

| Moduli | Përgjegjësia |
|---|---|
| `src/text.py` | Unicode NFC dhe case folding për tokenët |
| `src/embedding_loader.py` | Leximi i fastText, kontrolli i dimensioneve dhe i vlerave numerike |
| `src/dictionary_loader.py` | Leximi i MUSE, filtrimi dhe kontrolli i mbivendosjeve |
| `src/preprocessing.py` | Ndërtimi i matricave dhe grupimi i përkthimeve |
| `src/experiments.py` | Ndarja sipas fjalës burimore dhe subset-et e riprodhueshme |

Skriptet e eksperimenteve i lexojnë burimet nga `data/raw/` dhe përdorin të njëjtat funksione të përgatitjes. Matricat te `data/processed/` shërbejnë edhe si artefakte të kontrollueshme të kësaj faze.

### Artefaktet dhe output-et e krijuara

| Artefakti | Përmbajtja |
|---|---|
| `data/processed/data_summary.json` | Mbulimi dhe kontrollet e burimeve |
| `data/processed/training_matrices.npz` | Matricat burimore dhe target të normalizuara |
| `data/processed/train_pairs.csv` | Çiftet e mbajtura për trajnim |
| `data/processed/test_gold.json` | Përkthimet e pranuara për çdo fjalë testuese |
| `data/processed/preprocessing_summary.json` | Dimensionet, numërimet dhe ndarjet |
| `results/data_manifest.json` | URL-të, madhësitë dhe SHA-256 e katër input-eve |

Manifesti i burimeve krijohet nga ekzekutimi i plotë `scripts/reproduce.py`. Përshkrimi i veçantë i të dhënave gjendet te [data/README.md](data/README.md).

### Teknikat e zbatuara dhe lidhja me lëndën

| Teknika | Përdorimi në projekt |
|---|---|
| Përfaqësimi distribucional | fastText përfaqëson fjalët me vektorë numerikë |
| Normalizimi i tekstit | Bashkon forma ekuivalente Unicode dhe ndryshime kapitalizimi |
| Normalizimi L2 | Përgatit vektorët për krahasim sipas drejtimit |
| Mësimi i mbikëqyrur | Çiftet MUSE mësojnë lidhjen ndërmjet gjuhëve |
| Ndarja train/validation/test | Ndan trajnimin, zgjedhjen e parametrave dhe raportimin |
| Kërkimi i fqinjëve më të afërt | Rendit kandidatët anglisht për çdo query shqip |
| Vlerësimi i renditjes | Mat P@1, P@5 dhe MRR për përkthimet e listuara |

### Ekzekutimi i projektit

#### Parakushtet dhe instalimi

Riprodhimi i regjistruar përdor Python 3.13.3 dhe NumPy 2.2.5. Pjesa kryesore e programit kërkon vetëm NumPy. `requirements-dev.txt` shton pytest për teste dhe Matplotlib për figura.

Nga PowerShell:

```powershell
git clone https://github.com/fatjetagashi/albanian-english-semantic-alignment.git
cd albanian-english-semantic-alignment
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-dev.txt
```

#### Ekzekutimi i plotë

```powershell
python -m scripts.reproduce
```

Komanda shkarkon burimet që mungojnë, përgatit të dhënat, ekzekuton krahasimet fillestare dhe studimin me katër seeds, zgjedh konfigurimin e fazës së tretë dhe rigjeneron figurat. Shkarkimi i parë i vektorëve është rreth 524 MB.

Kur katër input-et ekzistojnë te `data/raw/`:

```powershell
python -m scripts.reproduce --skip-download
```

#### Verifikimi dhe demonstrimi

```powershell
python -m pytest -q
python -m scripts.translate aeroport acidi mishi altlink
```

Testet ekzekutohen veçmas nga riprodhimi. Suite aktuale përmban **53 teste**, të cilat mbulojnë të dhënat, formulat numerike, renditjen dhe përdorimin e modelit të ruajtur.

### Rezultati final i përgatitjes

Faza e parë siguron 6,838 çifte trajnimi dhe 1,468 fjalë testuese me të paktën një përkthim të kërkueshëm. Nuk ka mbivendosje të çifteve ose të fjalëve shqipe ndërmjet train dhe test.

Për validation ndahen 20% e fjalëve burimore të train me seed 42. Të gjitha përkthimet e së njëjtës fjalë qëndrojnë bashkë. Kjo jep **5,476 çifte për fitting** dhe **987 fjalë për validation**. Pas zgjedhjes së konfigurimit, trajnimi final përdor të gjitha çiftet train të mbajtura.

---

## 02 Modelimi dhe analiza

### Qasja e përgjithshme

Faza e dytë dallon dy vendime: **si mësohet hartëzimi** dhe **si renditen kandidatët**. Procrustes dhe RCSLS mësojnë matricën `W`. Cosine dhe CSLS përdoren gjatë kërkimit të përkthimeve.

Krahasimet mbajnë të njëjtët vektorë, fjalor train, fjalë testuese dhe kandidatë anglisht. Kështu, ndikimi i një rregulli të ri renditjeje mund të ndahet nga ndikimi i një objektivi tjetër trajnimi.

### Procrustes për përafrimin e embeddings

#### Input-i dhe ideja

Matricat `X` dhe `Y` përmbajnë vektorët e çifteve shqip–anglisht, në të njëjtin rend. Kërkojmë një matricë ortogonale `W` që i afron `X @ W` me `Y`, duke ruajtur marrëdhëniet gjeometrike ndërmjet vektorëve burimorë.

```text
minimize ||XW − Y||²
subject to WᵀW = I
```

#### Fragment kyç i kodit

Logjika kryesore e `learn_orthogonal_mapping` në `src/alignment.py` është:

```python
source = normalize_rows(source_vectors)
target = normalize_rows(target_vectors)
left, _, right_transposed = np.linalg.svd(source.T @ target)
return left @ right_transposed
```

Një vektor shqip i normalizuar shumëzohet nga e djathta me `W`. Kandidatët pastaj kërkohen në fjalorin anglisht.

### Cosine dhe CSLS për renditjen e kandidatëve

**Cosine similarity** mat afërsinë ndërmjet drejtimeve të vektorëve. Disa kandidatë mund të dalin afër shumë query-ve dhe të kthehen tepër shpesh si përgjigje. Ky fenomen njihet si *hubness*.

**CSLS**, ose *Cross-domain Similarity Local Scaling*, e korrigjon afërsinë sipas dendësisë së fqinjësive:

```text
CSLS(x, y) = 2 cosine(xW, y) − r_target(xW) − r_source(y)
```

Përdoren 10 fqinjë. Për një query të pandryshuar, `r_target(xW)` është konstante për të gjithë kandidatët dhe mund të hiqet nga llogaritja e renditjes. Kërkimi final përfshin **99,982 fjalë anglisht**; referencat shqip për dendësinë përdorin 10,000 vektorët e parë.

Llogaritjet kryhen në blloqe për të kufizuar memorien. Nuk ruhet një matricë e plotë me të gjitha kombinimet referencë–kandidat.

### RCSLS për mësimin e hartëzimit

#### Ideja dhe trajnimi

RCSLS nis nga matrica e Procrustes dhe e përditëson sipas një objektivi që merr parasysh edhe fqinjët konkurrues të përkthimeve të njohura. Gjatë këtij përmirësimi, matrica nuk kufizohet të mbetet ortogonale.

| Parametri | Konfigurimi |
|---|---|
| Inicializimi | Procrustes |
| Learning rates të krahasuara | 1, 10, 25, 50 |
| Checkpoints | 10 dhe 20 përditësime |
| Kriteri i zgjedhjes | Validation MRR |
| Konfigurimi i zgjedhur | Learning rate 25, 10 përditësime |
| Fqinjët në objektiv | 10 |
| Pool negativ | 10,000 vektorët e parë për gjuhë |
| Kërkimi final | Të gjithë 99,982 kandidatët anglisht |

Objektivi i trajnimit përdor dot products të input-eve të normalizuara. Vektorët e hartëzuar normalizohen sërish për retrieval. Një hap që e rrit objektivin zvogëlohet me backtracking.

#### Validimi

Tetë kombinimet e learning rate dhe checkpoint krahasohen në të njëjtat 987 fjalë validation. Konfigurimi i zgjedhur ritrajnohet me të gjitha 6,838 çiftet train përpara vlerësimit në test. Implementimi gjendet te `src/rcsls.py`, ndërsa eksperimenti te `scripts/rcsls/compare_rcsls.py`.

### Ndikimi i madhësisë së fjalorit të trajnimit

Ky eksperiment përdor **Procrustes + cosine**. Çiftet për 1,000, 3,000 dhe 5,000 janë subset-e të futura brenda njëri-tjetrit; madhësia e fundit përdor gjithë train.

| Çifte train | P@1 (%) | P@5 (%) | MRR × 100 |
|---:|---:|---:|---:|
| 1,000 | 24.73 | 43.60 | 33.99 |
| 3,000 | 34.13 | 56.13 | 44.43 |
| 5,000 | 36.85 | 58.86 | 46.91 |
| 6,838 | 38.15 | 59.95 | 48.26 |

Për të kontrolluar ndjeshmërinë ndaj përzgjedhjes së çifteve, eksperimenti përsëritet me seeds 42, 7, 101 dhe 2026:

| Çifte train | Diapazoni i P@1 në katër seeds (%) |
|---:|---:|
| 1,000 | 22.62–24.73 |
| 3,000 | 32.97–34.33 |
| 5,000 | 36.31–37.94 |
| 6,838 | 38.15–38.15 |

Përfitimi më i madh shfaqet kur kalojmë nga 1,000 në 3,000 çifte. Në buxhetin e plotë përdoren të njëjtat çifte dhe i njëjti rend, prandaj katër rezultatet përputhen. Ky është studim i baseline-it Procrustes + cosine, jo i sistemit final me bonus.

### Eksperimenti me self-learning

`scripts/muse_self_learning/compare_refinement.py` krijon pseudo-çifte nga fqinjët e ndërsjellë me CSLS dhe mëson sërish hartëzimin. Në këtë variant, pseudo-çiftet **zëvendësojnë** çiftet e fitting-ut të mbikëqyrur.

| Iteracioni | Validation MRR × 100 |
|---:|---:|
| 0, inicializimi | 65.02 |
| 1 | 61.99 |
| 2 | 61.71 |

Meqë rezultati në validation u ul, asnjë iteracion self-learning nuk u përdor në sistemin final. Përfundimi vlen për këtë rregull përditësimi dhe konfigurim të eksperimentit.

### Metrikat e vlerësimit

Për çdo fjalë shqipe marrim pozicionin `R` të përkthimit të parë të pranuar nga fjalori. Kur ka disa përkthime, secili prej tyre mund të plotësojë kriterin.

| Metrika | Interpretimi |
|---|---|
| P@1 | Pjesa e query-ve me një përgjigje të pranuar në vendin e parë |
| P@5 | Pjesa e query-ve me të paktën një përgjigje të pranuar brenda pesë vendeve të para |
| MRR | Mesatarja e `1 / R` për të gjitha query-t |

P@5 këtu është *hit rate*: nuk është përqindja e përgjigjeve të sakta brenda secilës listë me pesë kandidatë. Në tabela, MRR shumëzohet me 100 për lehtësi krahasimi. Barazimet në score zgjidhen sipas rendit të fjalorit anglisht, si në metrika ashtu edhe në listat e shfaqura.

### Krahasimi i harmonizuar i metodave

Të gjitha rreshtat më poshtë përdorin 1,468 fjalë testuese dhe 99,982 kandidatë anglisht:

| Metoda | P@1 (%) | P@5 (%) | MRR × 100 |
|---|---:|---:|---:|
| Procrustes + cosine | 38.15 | 59.95 | 48.26 |
| Procrustes + CSLS | 41.62 | 63.83 | 52.20 |
| **RCSLS + CSLS** | 44.28 | 64.44 | 53.61 |

Kalimi nga cosine te CSLS përmirëson P@1 të Procrustes nga 38.15% në 41.62%. Me CSLS të pandryshuar, RCSLS arrin 44.28%. Këto dy krahasime veçojnë ndryshimin e retrieval nga ndryshimi i hartëzimit.

Krahasimi i çiftuar i RCSLS me Procrustes + CSLS jep 91 query të reja të sakta në vendin e parë dhe 52 humbje, me fitim neto 39 query. Intervali 95% për përmirësimin e P@1 është 1.02–4.22 pikë përqindjeje. Përmirësimi i P@5 ka interval që përfshin zeron.

### Ekzekutimi i fazës së dytë

Pas shkarkimit dhe kontrollit të input-eve:

```powershell
python -m scripts.procrustes_csls.run_alignment --retrieval-metric cosine
python -m scripts.procrustes_csls.compare_retrieval_methods
python -m scripts.rcsls.compare_rcsls
python -m scripts.procrustes_csls.compare_training_sizes
python -m scripts.muse_self_learning.compare_refinement
```

Riprodhimi i plotë me `scripts.reproduce` përfshin edhe përsëritjen e studimit të madhësisë me katër seeds dhe bashkimin e rezultateve për raportim.

### Artefaktet e krijuara nga modelet

| Artefakti | Roli |
|---|---|
| `models/orthogonal_mapping.npy` | Hartëzimi Procrustes |
| `models/rcsls_mapping.npy` | Hartëzimi RCSLS |
| `results/retrieval_method_comparison.json` | Cosine kundrejt CSLS |
| `results/rcsls_comparison.json` | Parametrat, validation, test dhe intervalet e çiftuara |
| `results/rcsls_comparison_queries.csv` | Ranku dhe pesë kandidatët për secilën query, për të dy hartëzimet |
| `results/training_size_comparison.csv` | Krahasimi i buxheteve të trajnimit me seed 42 |
| `results/training_size_seeds.csv` | Rezultatet e të katër seeds |
| `results/refinement_comparison.json` | Historiku i self-learning në validation |
| `results/query_analysis.json` | Analiza e query-ve për krahasimin fillestar |

Përmbledhjet e shqyrtuara ruhen te `results/`. Daljet e përkohshme, si `alignment_metrics.json`, `alignment_predictions.csv` dhe `rcsls_predictions.csv`, krijohen nën `results/generated/` gjatë riprodhimit dhe përjashtohen nga Git.

### Vizualizimet e fazës së dytë

#### Përmirësimet e çiftuara të RCSLS

![Fitimet e RCSLS kundrejt Procrustes me CSLS](docs/report/figures/paired_gains.png)

Pikat tregojnë diferencën e secilës metrikë; vijat tregojnë intervalet 95% të bootstrap. Meqë intervali i P@5 kalon nëpër zero, ky kampion nuk jep përmirësim të qartë për këtë metrikë.

#### Ndikimi i numrit të çifteve train

![Performanca sipas madhësisë së train](docs/report/figures/training_size_comparison.png)

Figura përdor Procrustes + cosine me seed 42. Të gjitha madhësitë vlerësohen mbi të njëjtat query dhe kandidatë, kështu që ndryshimi kryesor është sasia e mbikëqyrjes.

---

## 03 Rievaluimi dhe përmirësimi i modelit

### Rrjedha metodologjike e fazës së tretë

Faza e tretë ndërtohet mbi eksperimentin fillestar dhe ruan të njëjtat burime, fjalor dhe query testuese. `scripts/improve_alignment.py` krahason dy ndryshime të vogla: qendërzimin e vektorëve dhe një bonus për kandidatin me shkrim identik.

Rrjedha e skriptit është:

1. Lexohen vektorët dhe fjalori train.
2. Train ndahet në fitting dhe validation sipas fjalës shqipe.
3. Krahasohen 16 konfigurime vetëm në validation.
4. Zgjidhet konfigurimi me MRR më të lartë.
5. Lexohet fjalori test dhe kontrollohet ndarja nga train.
6. Modeli ritrajnohet me gjithë train dhe bëhet vlerësimi final.
7. Ruhen modeli, metrikat, intervalet dhe rezultatet për secilën query.

### Pika fillestare e fazës së tretë

Pika e nisjes është **RCSLS + CSLS**, me learning rate 25, 10 përditësime, pool negativ 10,000 dhe 10 fqinjë CSLS. Learning rate dhe numri i përditësimeve mbahen të pandryshuar nga zgjedhja e mëparshme në validation.

Kështu, kërkimi i ri fokusohet në përgatitjen e vektorëve dhe sinjalin shtesë të shkrimit.

### Qendërzimi i vektorëve

Krahas përgatitjes fillestare, testohet kjo alternativë:

```text
Normalizim L2 → zbritje e mesatares së gjuhës → normalizim L2 përsëri
```

Funksioni `prepare_vectors` në `src/alignment.py` përdor vektorët e paetiketuar të fjalorit të mbajtur për të llogaritur mesataren. I njëjti transformim zbatohet në rreshtat e trajnimit, query-t, kandidatët dhe referencat e CSLS.

Qendërzimi nuk u zgjodh nga validation. Ky rezultat ruhet në tabelën e kandidatëve dhe në JSON, ndërsa modeli final përdor përgatitjen fillestare.

### Bonusi i shkrimit identik

Për disa fjalë, sidomos emra, shkurtesa dhe tokenë teknikë, fjalori pranon të njëjtin shkrim në të dy gjuhët. Bonusi shtohet kur tokeni shqip dhe kandidati anglisht janë identikë pas normalizimit.

```text
score(x, y) = 2 cosine(xW, y) − r_source(y)
              + bonus × indicator(x == y)
```

#### Fragment kyç i kodit

Pjesa përkatëse në `src/evaluation.py`:

```python
scores = similarities[row_index]
if source in candidate_index:
    scores[candidate_index[source]] += spelling_bonus
```

Rregulli kontrollon vetëm shkrimin e query-t dhe të kandidatit. Nuk kontrollon përgjigjen e saktë, nuk etiketon prejardhjen e fjalëve dhe nuk shpërblen shkrime të përafërta si `aeroport` dhe `airport`. Nëse dy forma identike kanë kuptime të ndryshme, bonusi mund të shtojë një gabim.

### Tabela e kandidatëve të testuar

Dy zgjedhje për qendërzimin, dy hartëzime dhe katër bonuse japin **16 konfigurime**. Tabela përmban vetëm rezultatet në validation:

| Qendërzim | Hartëzimi | Bonusi | Validation P@1 (%) | Validation P@5 (%) | Validation MRR × 100 |
|---|---|---:|---:|---:|---:|
| Jo | Procrustes | 0.0 | 57.35 | 73.76 | 65.02 |
| Jo | Procrustes | 0.1 | 63.83 | 78.82 | 70.75 |
| Jo | Procrustes | 0.2 | 66.97 | 81.36 | 73.55 |
| Jo | Procrustes | 0.4 | 68.79 | 83.49 | 75.60 |
| Jo | RCSLS | 0.0 | 59.68 | 75.68 | 66.70 |
| Jo | RCSLS | 0.1 | 66.06 | 80.95 | 72.66 |
| Jo | RCSLS | 0.2 | 69.71 | 83.08 | 75.67 |
| Jo | RCSLS | 0.4 | 71.33 | 85.31 | 77.50 |
| Po | Procrustes | 0.0 | 56.94 | 74.16 | 64.89 |
| Po | Procrustes | 0.1 | 62.72 | 78.62 | 69.94 |
| Po | Procrustes | 0.2 | 65.75 | 80.75 | 72.61 |
| Po | Procrustes | 0.4 | 68.19 | 82.88 | 74.88 |
| Po | RCSLS | 0.0 | 59.37 | 75.38 | 66.63 |
| Po | RCSLS | 0.1 | 65.75 | 80.04 | 72.31 |
| Po | RCSLS | 0.2 | 69.10 | 82.37 | 75.06 |
| Po | RCSLS | 0.4 | 70.92 | 84.80 | 77.11 |

#### Kandidati final i zgjedhur

| Zgjedhja | Konfigurimi |
|---|---|
| Hartëzimi | RCSLS |
| Retrieval | CSLS |
| Qendërzimi | Jo |
| Bonusi i shkrimit identik | 0.4 |
| Kriteri | MRR më i lartë në validation |
| Training pairs pas zgjedhjes | 6,838 |
| Test queries | 1,468 |
| Kandidatë anglisht | 99,982 |

### Krahasimi para dhe pas përmirësimit

| Sistemi | P@1 (%) | P@5 (%) | MRR × 100 |
|---|---:|---:|---:|
| RCSLS + CSLS | 44.28 | 64.44 | 53.61 |
| **RCSLS + CSLS + bonus 0.4** | 62.67 | 79.43 | 70.19 |

**Hartëzimi është i njëjtë në të dy rreshtat.** Meqë qendërzimi nuk u zgjodh, ndryshimi i rezultatit vjen nga bonusi i shkrimit. Kjo e bën sistemin final një kombinim të embeddings me një sinjal ortografik.

#### Diferencat dhe intervalet e besimit

| Metrika | Fitimi në pikë përqindjeje | Intervali 95% |
|---|---:|---:|
| P@1 | 18.39 | 16.35 deri 20.50 |
| P@5 | 14.99 | 13.15 deri 16.89 |
| MRR × 100 | 16.58 | 14.74 deri 18.48 |

Intervalet llogariten me 10,000 resamples të çiftuara të query-ve dhe seed 42. Të dy sistemet marrin të njëjtat query në çdo resample. Intervalet kushtëzohen nga modelet dhe benchmark-u i përdorur; nuk përfshijnë pasigurinë nga projektimi i eksperimentit pasi ishin parë rezultatet e mëparshme.

### Analiza e gabimeve dhe e shkrimit identik

Përveç mesatareve, kontrollohen ndryshimet në secilën fjalë. Në 361 query, gold set pranon edhe shkrimin identik. Në 1,107 të tjerat, përgjigjja e pranuar kërkon shkrim tjetër.

| Grupi sipas gold set | Query | Top-one hits pa bonus | Top-one hits me bonus |
|---|---:|---:|---:|
| Shkrimi identik pranohet si përgjigje | 361 | 74 | 356 |
| Kërkohet shkrim tjetër | 1,107 | 576 | 564 |

Fitimi përqendrohet te grupi i shkrimit identik. Në grupin tjetër, numri i përgjigjeve të sakta në vendin e parë ulet nga 576 në 564. Këto humbje ruhen bashkë me përmirësimet, në mënyrë që rezultati final të mos paraqitet vetëm përmes shembujve të suksesshëm.

Grupet përdorin gold set vetëm për analizën pas vlerësimit. Modeli nuk i merr këto etiketa kur rendit kandidatët. Një rregull që do ta kopjonte gjithmonë input-in do të arrinte 24.59% në këtë benchmark; sistemi final ruan kërkimin semantik dhe shton një peshë të kufizuar për shkrimin identik.

`results/improvement_comparison_queries.csv` ruan fjalën shqip, përgjigjet e pranuara, rankun bazë, rankun e hartëzimit të zgjedhur pa bonus dhe rankun final. `results/query_analysis.json` i përket krahasimit fillestar Procrustes/RCSLS.

### Mbulimi dhe kufizimet e vlerësimit

Sistemi final ka **920 përgjigje të sakta në vendin e parë** dhe **1,166 brenda pesë vendeve të para**, mbi 1,468 query të vlerësueshme.

Kur 32 query-t e përjashtuara numërohen si gabime, rezultatet për 1,500 fjalët fillestare bëhen:

| Denominatori | P@1 (%) | P@5 (%) |
|---|---:|---:|
| 1,468 query të vlerësueshme | 62.67 | 79.43 |
| 1,500 query fillestare | 61.33 | 77.73 |

Kufizimet kryesore janë:

- kufiri prej 100,000 rreshtash ishte zgjedhur fillimisht pjesërisht sipas mbulimit të testit;
- faza e tretë u projektua pasi benchmark-u ishte shqyrtuar, prandaj nuk përfaqëson një test të ri të pavarur;
- validation merret nga brezi i train, ndërsa testi MUSE nga një brez tjetër frekuence;
- embeddings statike nuk zgjedhin kuptim të ndryshëm sipas fjalisë;
- fjalori mund të mos i listojë të gjitha përkthimet e pranueshme;
- fitimi nga shkrimi identik duhet dalluar nga përmirësimi i vetë hartëzimit semantik.

Këto pika kufizojnë përgjithësimin e rezultateve përtej fjalorit dhe protokollit të raportuar.

### Ekzekutimi dhe riprodhueshmëria e fazës së tretë

Kur input-et ekzistojnë te `data/raw/`:

```powershell
python -m scripts.improve_alignment
python -m scripts.plot_results
python -m scripts.translate aeroport acidi mishi altlink
```

Për të riprodhuar të gjitha fazat bashkë:

```powershell
python -m scripts.reproduce --skip-download
python -m pytest -q
```

`scripts.reproduce` ekzekuton fazën e tretë pas krahasimeve fillestare, kështu që `selected_model.npz` në fund përmban konfigurimin final. Nëse ekzekutohet veçmas `scripts.rcsls.compare_rcsls`, ruhet modeli fillestar; për ta rikthyer modelin final duhet ekzekutuar sërish `scripts.improve_alignment`.

`scripts.translate` lexon nga modeli flag-un e qendërzimit, peshën e bonusit dhe madhësitë e retrieval. Dy teste të veçanta kontrollojnë përputhjen e lookup me evaluatorin, me dhe pa qendërzim. Testohet edhe që rregulli i shkrimit jep të njëjtën renditje pavarësisht gold answers.

### Artefaktet e fazës së tretë

| Artefakti | Përmbajtja |
|---|---|
| `models/selected_model.npz` | `W`, metoda, qendërzimi, bonusi, madhësia e fjalorit, referencat dhe fqinjët |
| `results/improvement_comparison.json` | 16 konfigurimet validation, zgjedhja finale, test metrics dhe bootstrap |
| `results/improvement_comparison_queries.csv` | Ranket dhe kandidatët për secilën query |
| `docs/report/figures/improvement_comparison.png` | Krahasimi vizual para dhe pas bonusit |

### Vizualizimi i fazës së tretë

![Rezultatet para dhe pas bonusit të shkrimit identik](docs/report/figures/improvement_comparison.png)

Figura përmbledh P@1, P@5 dhe MRR të RCSLS + CSLS dhe të sistemit final. Burimi i saj është `results/improvement_comparison.json`; rigjenerohet me `python -m scripts.plot_results`.

### Kush përfiton dhe si?

#### 1. Studentët dhe hulumtuesit e NLP-së

Projekti ofron një shembull të riprodhueshëm të përafrimit shqip–anglisht. Metodat janë të ndara në funksione dhe krahasimet ruajnë të njëjtat kushte vlerësimi. [Udhëzuesi në shqip](docs/guide_sq.md) shpjegon rrjedhën, formulat dhe rendin e leximit të kodit.

#### 2. Puna me fjalorë dygjuhësh

Lista e kandidatëve mund të përdoret si pikënisje për shqyrtim njerëzor. Një kandidat semantikisht i afërt nuk është gjithmonë përkthimi i saktë, prandaj sugjerimet kërkojnë kontroll para se të përfshihen në një fjalor.

#### 3. Studimet për burimet shqipe

Rezultatet për secilën fjalë mund të ndihmojnë në studimin e ndikimit të frekuencës, formave të lakuara, emrave dhe shkrimit identik. Eksperimenti jep një pikë krahasimi për metoda të tjera që ruajnë të njëjtin protokoll.

---

## Konkluzione

Procrustes mëson një lidhje të përdorshme ndërmjet hapësirave shqipe dhe angleze. Ndryshimi i retrieval nga cosine në CSLS e përmirëson baseline-in, ndërsa RCSLS jep rezultat më të mirë në vendin e parë mes dy hartëzimeve të krahasuara.

Më shumë çifte train ndihmojnë, veçanërisht në buxhetet më të vogla. Self-learning i testuar dhe qendërzimi nuk u zgjodhën nga validation, ndaj nuk përdoren në konfigurimin final.

RCSLS + CSLS me bonus 0.4 arrin **62.67% P@1**, **79.43% P@5** dhe **70.19 MRR × 100**. Rezultati pa bonus mbetet pjesë e raportimit, sepse përmirësimi shtesë vjen nga shkrimi identik. Përfundimet vlejnë për drejtimin shqip–anglisht, burimet dhe fjalorin e përcaktuar në këtë projekt.

---

## Perspektiva të ardhshme dhe rekomandime

#### Vlerësim mbi një test të ri të pavarur

Të fiksohen paraprakisht fjalori, konfigurimi dhe rregulli i bonusit, pastaj të vlerësohen mbi fjalë shqipe të mbledhura veçmas nga benchmark-u aktual.

#### Analizë sipas frekuencës dhe morfologjisë

Të krahasohen fjalët e shpeshta dhe të rralla, format bazë dhe format e lakuara. Kjo do të ndihmonte për të kuptuar më mirë dallimin ndërmjet validation dhe testit.

#### Kontroll njerëzor i përkthimeve alternative

Të shqyrtohen kandidatët që duken të pranueshëm, por nuk gjenden në gold set. Kjo do të dallonte gabimet e renditjes nga mungesat e fjalorit.

#### Përdorimi i kontekstit

Një zgjerim mund të marrë parasysh fjalën brenda fjalisë dhe të vlerësojë veçmas zgjedhjen e kuptimit. Ky do të ishte eksperiment i ri me protokoll dhe të dhëna të përshtatshme.

---

## Anëtarët e grupit

- **Diellza Përvetica**
- **Fatjeta Gashi**

---

## Acknowledgments

- Universiteti i Prishtinës “Hasan Prishtina” dhe Fakulteti i Inxhinierisë Elektrike dhe Kompjuterike.
- Prof. Asst. Dr. Mërgim H. Hoti dhe MSc. Blend Berisha për udhëheqjen e lëndës.
- Autorët e fastText dhe MUSE për burimet publike të përdorura në eksperiment.

---

## Dokumentimi dhe referencat

### Dokumentimi i projektit

- [Metodologjia](docs/methodology.md)
- [Rezultatet dhe analiza](docs/results.md)
- [Udhëzuesi për mësimin dhe prezantimin e kodit](docs/guide_sq.md)
- [Burimet dhe përgatitja e të dhënave](data/README.md)
- [Raporti IEEE në PDF](docs/report/Cross_Lingual_Embeddings_Albanian_English_IEEE.pdf)
- [Raporti i redaktueshëm në Word](docs/report/Cross_Lingual_Embeddings_Albanian_English_IEEE.docx)

### Referencat kryesore

1. P. Bojanowski et al., [Enriching Word Vectors with Subword Information](https://aclanthology.org/Q17-1010/), 2017.
2. C. Xing et al., [Normalized Word Embedding and Orthogonal Transform for Bilingual Word Translation](https://aclanthology.org/N15-1104/), 2015.
3. G. Lample et al., [Word Translation Without Parallel Data](https://openreview.net/forum?id=H196sainb), 2018.
4. A. Joulin et al., [Loss in Translation: Learning Bilingual Word Mapping with a Retrieval Criterion](https://aclanthology.org/D18-1330/), 2018.
5. M. Artetxe et al., [A robust self-learning method for fully unsupervised cross-lingual mappings of word embeddings](https://aclanthology.org/P18-1073/), 2018.
6. P. Riley dhe D. Gildea, [Orthographic Features for Bilingual Lexicon Induction](https://aclanthology.org/P18-2062/), 2018.
7. Y. Kementchedjhieva et al., [Lost in Evaluation: Misleading Benchmarks for Bilingual Dictionary Induction](https://aclanthology.org/D19-1328/), 2019.

Vektorët fastText shpërndahen nën licencën CC BY-SA 3.0. Detajet e burimit gjenden te [fastText Wiki vectors](https://fasttext.cc/docs/en/pretrained-vectors.html) dhe [MUSE](https://github.com/facebookresearch/MUSE).
