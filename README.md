# Cross-Lingual Word Embeddings for Albanian-English Semantic Alignment

*Përputhja semantike e përfaqësimeve vektoriale të fjalëve shqip-anglisht*

Ky projekt akademik i përpunimit të gjuhës natyrore shqyrton përputhjen e vektorëve të fjalëve në shqip dhe anglisht, të trajnuar veçmas. Krahasohet metoda bazë e mbikëqyrur Orthogonal Procrustes me hartëzimin e mbikëqyrur RCSLS, ndërsa për gjetjen e përkthimeve në anglisht përdoret CSLS.

## Të dhënat akademike

| Fusha | Të dhënat |
|---|---|
| Universiteti | University of Prishtina "Hasan Prishtina" |
| Fakulteti | Faculty of Electrical and Computer Engineering |
| Programi | Computer and Software Engineering |
| Niveli i studimeve | Master, Semestri III |
| Lënda | Natural Language Processing (NLP), viti akademik 2026/27 |
| Mësimdhënësit | Prof. Asst. Dr. Mërgim H. Hoti, MSc. Blend Berisha |
| Studentët kontribues | Diellza Pervetica, Fatjeta Gashi |
| Tema e projektit | Cross-Lingual Word Embeddings for Albanian-English Semantic Alignment |

## Qëllimi i projektit

Projekti trajton induksionin e leksikut dygjuhësh: duke pasur një fjalë shqipe si hyrje, synohet të gjendet përkthimi i saj në anglisht duke i vendosur në një hapësirë të përbashkët vektorët e fjalëve të trajnuar veçmas për secilën gjuhë. Eksperimenti krahason metodën bazë Orthogonal Procrustes me RCSLS, si dhe kërkimin me kosinus me Cross-domain Similarity Local Scaling (CSLS).

Pyetja kryesore është nëse trajnimi me RCSLS dhe kërkimi me CSLS e përmirësojnë gjetjen e përkthimeve shqip-anglisht, krahasuar me Procrustes, kur të dy metodat përdorin të njëjtët vektorë fastText dhe të njëjtat pyetje testimi nga MUSE.

## Rezultati kryesor

RCSLS me kërkim CSLS u përzgjodh sipas MRR-së në validim, përpara vlerësimit përfundimtar në test. Modeli u trajnua me 6,838 çifte shqip-anglisht që kishin vektorë dhe u vlerësua me 1,468 fjalë burimore shqipe të papara gjatë trajnimit, kundrejt 99,982 fjalëve angleze.

| Metoda në test | P@1 | P@5 | MRR |
|---|---:|---:|---:|
| Procrustes + kosinus | 38.15% | 59.95% | 48.26% |
| Procrustes + CSLS | 41.62% | 63.83% | 52.20% |
| **RCSLS + CSLS** | **44.28%** | **64.44%** | **53.58%** |

P@1 mat përqindjen e pyetjeve për të cilat një përkthim i vlefshëm renditet i pari; P@5 mat nëse një përkthim i tillë gjendet ndër pesë rezultatet e para. MRR (renditja mesatare reciproke) e merr parasysh pozitën e përkthimit të parë të vlefshëm në listë.

Gjatë trajnimit të RCSLS përdoren grupet e fqinjësisë me 10,000 vektorët e parë të renditur sipas frekuencës për secilën gjuhë. Gjatë vlerësimit përfundimtar, kërkimi bëhet në të gjithë fjalorin e ruajtur të anglishtes. Rezultatet e plota, krahasimet në validim dhe kufizimet përshkruhen te [docs/results.md](docs/results.md).

Përmirësimi i çiftuar në P@1 është 2.66 pikë përqindjeje, me interval 95% të bootstrap-it sipas pyetjeve prej 1.02 deri në 4.22 pikë. Nëse pyetjet e përjashtuara llogariten si gabime, P@1 është 43.33% për të gjitha 1,500 fjalët origjinale të testimit.

Për pyetjet e njëjta të testimit, MRR rritet me 1.38 pikë [0.35, 2.40]. Përmirësimi në P@5 është 0.61 pikë [-0.68, 1.91]; intervali përfshin zero, prandaj kampioni i testimit nuk tregon përmirësim të qartë në P@5. Këto intervale krahasojnë metodat në të njëjtat pyetje testimi dhe nuk e matin performancën për çdo fjalë shqipe.

## Projektimi i vlerësimit

Fjalori i trajnimit MUSE ndahet sipas fjalës burimore shqipe: 80% përdoret për të trajnuar secilin kandidat të validimit, ndërsa 20% mbahet veç për përzgjedhjen e modelit. Kjo jep 5,476 çifte trajnimi dhe 987 pyetje validimi. Konfigurimi përfundimtar i RCSLS zgjidhet sipas MRR-së në validim dhe më pas ritrajnohet me të gjitha 6,838 çiftet e ruajtura. Ndarja zyrtare e testimit përdoret për krahasimin përfundimtar të modelit të përzgjedhur me metodat bazë.

| Parametri | Vlera |
|---|---|
| Fara e rastësisë | 42 |
| Ndarja e validimit | 20%, e grupuar sipas fjalës burimore shqipe |
| Normat e të nxënit të provuara për RCSLS | 1, 10, 25, 50 |
| Iteracionet e kontrolluara për RCSLS | 10 dhe 20 |
| Konfigurimi i përzgjedhur për RCSLS | Norma e të nxënit 25, 10 iteracione |
| Grupi i fqinjësisë në trajnimin RCSLS | 10,000 vektorë të renditur sipas frekuencës për gjuhë |
| Kërkimi përfundimtar | CSLS me 10 fqinjë, mbi 99,982 kandidatë në anglisht |

Numri i shembujve në përzgjedhje dhe test, parametrat e kandidatëve dhe rezultatet e bootstrap-it gjenden te [results/rcsls_comparison.json](results/rcsls_comparison.json). Renditjet për secilën pyetje, të përdorura në krahasimin e çiftuar, gjenden te [results/rcsls_comparison_queries.csv](results/rcsls_comparison_queries.csv).

## Raporti përfundimtar

Raporti IEEE është i disponueshëm në format Word të redaktueshëm dhe në PDF:

- [Raporti në stilin IEEE (PDF)](docs/report/Cross_Lingual_Embeddings_Albanian_English_IEEE.pdf)
- [Skedari Word i redaktueshëm (DOCX)](docs/report/Cross_Lingual_Embeddings_Albanian_English_IEEE.docx)

Raporti A4 përdor format me dy kolona të stilit IEEE dhe përmban 25 referenca. Word-i është versioni burimor për redaktim, ndërsa PDF-ja është versioni i eksportuar përfundimtar.

## Të dhënat

Projekti përdor vektorët zyrtarë fastText të Wikipedia-s, të renditur sipas frekuencës, si dhe fjalorët zyrtarë të trajnimit dhe testimit MUSE për çiftin shqip-anglisht.

| Burimi | Objektet e përdorura | Atributet për objekt | Madhësia lokale | Burimi |
|---|---:|---:|---:|---|
| Nën-bashkësia fastText në shqip | 100,000 rreshta bruto; 99,863 fjalë pas normalizimit | fjala + 300 vlera vektoriale | 262,007,573 bajtë | [fastText `wiki.sq.vec`](https://dl.fbaipublicfiles.com/fasttext/vectors-wiki/wiki.sq.vec) |
| Nën-bashkësia fastText në anglisht | 100,000 rreshta bruto; 99,982 fjalë pas normalizimit | fjala + 300 vlera vektoriale | 261,485,723 bajtë | [fastText `wiki.en.vec`](https://dl.fbaipublicfiles.com/fasttext/vectors-wiki/wiki.en.vec) |
| Fjalori i trajnimit MUSE | 6,944 çifte unike; 6,838 të ruajtura | fjalë shqipe + fjalë angleze | 106,946 bajtë | [Ndarja e trajnimit MUSE](https://dl.fbaipublicfiles.com/arrival/dictionaries/sq-en.0-5000.txt) |
| Fjalori i testimit MUSE | 1,931 çifte unike; 1,890 të ruajtura | fjalë shqipe + fjalë angleze | 31,420 bajtë | [Ndarja e testimit MUSE](https://dl.fbaipublicfiles.com/arrival/dictionaries/sq-en.5000-6500.txt) |

Emrat e skedarëve `0-5000` dhe `5000-6500` tregojnë brezat e frekuencës së fjalëve burimore, jo numrin e rreshtave. Një fjalë shqipe mund të ketë disa përkthime në anglisht. Pas grupimit të tyre, ndarja e testimit përmban 1,468 fjalë burimore të ruajtura. Nuk ka mbivendosje të çifteve të sakta mes trajnimit dhe testimit, as të fjalëve burimore shqipe.

Për secilën gjuhë u morën 100,000 vektorët e parë. Kjo zgjedhje u bë pasi u krahasua mbulimi me 50,000 dhe 100,000 vektorë. Nën-bashkësia më e madhe mbulon 97.87% të pyetjeve të testimit, pa shkarkuar skedarin e plotë të tekstit për anglishten, i cili është rreth 6.6 GB. Vendimi për kufirin e fjalorit u ndikua edhe nga matja e mbulimit në fjalorin zyrtar të testimit; pra, të dhënat e testimit ndikuan në projektimin e të dhënave. Ky është kufizim metodologjik dhe rezultatet duhen interpretuar duke e pasur parasysh. Parametrat e modelit u përzgjodhën veçmas, në ndarjen e validimit.

Nga 1,500 fjalët burimore në testin origjinal, 32 nuk gjenden në fjalorin e ruajtur shqip. Metrikat e raportuara të kërkimit llogariten mbi 1,468 pyetjet me vektor shqip. Nëse 32 fjalët jashtë fjalorit llogariten si gabime, P@1 është 43.33% dhe P@5 është 63.07% mbi të gjitha 1,500 fjalët. Më shumë hollësi për të dhënat gjenden te [data/README.md](data/README.md).

## Struktura e depos

```text
data/       dokumentimi i burimeve të të dhënave
docs/       metodologjia, rezultatet dhe raporti përfundimtar
results/    përmbledhjet e rishikuara të eksperimenteve
scripts/    përgatitja e të dhënave dhe skriptet për metodat
  procrustes_csls/       metoda Procrustes dhe kërkimi me kosinus/CSLS
  rcsls/                 krahasimi i mbikëqyrur me RCSLS
  muse_self_learning/    rafinimi eksperimental i fjalorit automatik
src/        modulet për ngarkim, përputhje, vlerësim dhe eksperimente
tests/      testet e automatizuara dhe rastet kufitare
```

Të dhënat bruto dhe të përpunuara, si dhe modeli i trajnuar, ruhen lokalisht në dosje të përjashtuara nga `.gitignore`. Përmbledhjet e rishikuara të eksperimenteve dhe renditjet për secilën pyetje ruhen në `results/`, që metrikat të mund të kontrollohen pa ngarkuar në Git vektorët e mëdhenj fastText.

## Instalimi

Riprodhimi përfundimtar i dokumentuar u krye në Windows 11 me Python 3.13.14 dhe NumPy 2.2.5. Për riprodhim sa më të afërt, përdorni Python 3.13 dhe instaloni varësitë e projektit. Në PowerShell:

```powershell
git clone https://github.com/fatjetagashi/albanian-english-semantic-alignment.git
cd albanian-english-semantic-alignment
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-dev.txt
```

Për ekzekutimin e projektit nevojitet vetëm NumPy. Varësitë shtesë të zhvillimit instalojnë pytest për verifikim dhe Matplotlib për grafikët shkencorë.

## Riprodhimi i projektit

Ekzekutoni komandat nga dosja kryesore e depos.

Për të riprodhuar të gjitha krahasimet, studimin me katër fara, verifikimin e shumave kontrolluese të skedarëve burimorë dhe analizën e renditjeve për pyetje, përdorni një komandë:

```powershell
python -m scripts.reproduce
```

Nëse katër skedarët burimorë gjenden tashmë në `data/raw/`, ekzekutoni:

```powershell
python -m scripts.reproduce --skip-download
```

Ekzekutimi i plotë përfshin krahasimet e metodave, analizën e pasigurisë dhe studimin me katër fara për madhësinë e trajnimit; në mjedisin e dokumentuar zgjati rreth gjashtë minuta. Ai shkruan rezultatet e rishikuara CSV dhe JSON në `results/`, rigjeneron skedarët në `results/generated/` dhe ruan hartëzimin e përzgjedhur bashkë me parametrat e kërkimit te `models/selected_model.npz`. Modeli dhe skedarët ndërmjetës të gjeneruar përjashtohen nga Git. Skedari i parashikimeve të gjeneruara përdoret vetëm pas ekzekutimit të plotë; renditjet për pyetje të ruajtura te `results/rcsls_comparison_queries.csv` janë rezultatet përfundimtare të versionuara.

Për të kontrolluar riprodhimin dhe për të provuar përkthyesin:

```powershell
python -m pytest -q
python -m scripts.translate aeroport acidi mishi
```

Komanda e përkthimit kërkon `models/selected_model.npz`, të cilin e krijon ekzekutimi i plotë i riprodhimit. Nëse modeli mungon, ekzekutoni përsëri komandën e riprodhimit përpara se të përdorni përkthyesin.

Hapat individualë janë gjithashtu të disponueshëm:

1. Shkarkoni fjalorët MUSE dhe merrni 100,000 vektorët e parë fastText për secilën gjuhë:

   ```powershell
   python -m scripts.download_data --include-embeddings
   ```

2. Kontrolloni mbulimin dhe përgatitni skedarët e normalizuar për trajnim dhe testim:

   ```powershell
   python -m scripts.inspect_data
   python -m scripts.prepare_data
   ```

3. Riprodhoni metodën bazë Procrustes me kërkim sipas kosinusit:

   ```powershell
   python -m scripts.procrustes_csls.run_alignment --retrieval-metric cosine
   ```

4. Krahasoni Procrustes+CSLS me RCSLS+CSLS dhe përzgjidhni parametrat e RCSLS sipas MRR-së në validim:

   ```powershell
   python -m scripts.rcsls.compare_rcsls
   ```

5. Riprodhoni krahasimin e veçantë të madhësive të trajnimit për Procrustes+kosinus me farën 42:

   ```powershell
   python -m scripts.procrustes_csls.compare_training_sizes
   ```

6. Ekzekutoni të gjitha testet e automatizuara:

   ```powershell
   python -m pytest -q
   ```

Përdorni modelin e trajnuar për të gjetur kandidatë realë në anglisht:

```powershell
python -m scripts.translate aeroport acidi mishi
```

Kërkimi pranon fjalë me normalizim Unicode dhe shndërrim të shkronjave në të njëjtën formë. Nëse nuk ka vektor shqip për një fjalë, kjo raportohet qartë. Pesë sugjerimet e para përdorin të njëjtin fjalor kandidatësh, renditje për barazime dhe parametra CSLS si modeli i ruajtur.

Dy grafikët e raportit rigjenerohen nga rezultatet e rishikuara me `python -m scripts.plot_results`.

## Përmbledhja e metodës

Rrjedha e përpunimit zbaton normalizimin Unicode NFC dhe shndërrimin e shkronjave në të njëjtën formë, filtron çiftet e fjalorit pa vektorë dhe normalizon vektorët me normën L2. Metoda bazë Procrustes mëson një hartëzim ortogonal përmes zbërthimit në vlera singulare. RCSLS e rafinon këtë pikënisje me një objektiv të bazuar në kërkim; trajnimi i përzgjedhur përdor një grup fqinjësie prej 10,000 vektorësh për secilën gjuhë. Vlerësimi përfundimtar përdor CSLS mbi 99,982 fjalët e ruajtura në anglisht. Studimi i madhësisë së trajnimit është një analizë e veçantë Procrustes+kosinus.

Përkufizimet matematikore, vendimet e implementimit dhe kufizimet përshkruhen te [docs/methodology.md](docs/methodology.md).

### Interpretimi dhe kufizimet

- Vlerësimi përfshin vetëm fjalët e fjalorit që përfaqësohen në nën-bashkësitë e zgjedhura prej 100,000 rreshtash vektorialë. Ai nuk mat cilësinë e përkthimit për çdo fjalë shqipe ose për fjali të plota.
- Kufiri i fjalorit u ndikua pjesërisht nga mbulimi i pyetjeve të testimit. Ky kufizim shpjegohet këtu, në metodologji dhe në rezultatet e projektit.
- Intervali i besimit për ndryshimin në P@5 përfshin zeron. Rezultatet tregojnë përmirësim në P@1 dhe MRR për këtë bashkësi testimi, por nuk vërtetojnë përmirësim të qartë në P@5.
- Fjalori MUSE është një leksik standard krahasues. Mbulimi i fushave, variantet drejtshkrimore dhe fjalët me disa përkthime të vlefshme mund të ndikojnë rezultatet.

Në një eksperiment vijues më rigoroz, kufiri i fjalorit duhet të zgjidhet vetëm me të dhëna trajnimi ose validimi, pastaj modeli të vlerësohet një herë mbi një bashkësi të pavarur testimi. Mos i përshtatni kufirin aktual ose parametrat e modelit sipas rezultateve të raportuara në test.

## Testimi dhe verifikimi

Suita e testeve mbulon normalizimin e vektorëve, hartëzimin ortogonal, objektivin dhe gradientin RCSLS, leximin e fjalorëve dhe vektorëve, filtrimin e fjalëve pa vektorë, përkthimet e shumta të vlefshme, metrikat e kërkimit, hyrjet e pavlefshme dhe nën-bashkësitë e përsëritshme të trajnimit. Testet shtesë kontrollojnë pikët e barabarta, skedarët e cunguar të vektorëve dhe intervalet e bootstrap-it për krahasime të çiftuara. Suita aktuale përmban 49 teste. Ekzekutojeni nga dosja kryesore e depos:

```powershell
python -m pytest -q
```

## Referencat

[1] P. Bojanowski, E. Grave, A. Joulin, and T. Mikolov, "Enriching Word
Vectors with Subword Information," *Transactions of the Association for
Computational Linguistics*, vol. 5, pp. 135-146, 2017.
[doi:10.1162/tacl_a_00051](https://aclanthology.org/Q17-1010/)

[2] G. Lample, A. Conneau, M. Ranzato, L. Denoyer, and H. Jegou, "Word
Translation Without Parallel Data," in *International Conference on Learning
Representations*, 2018. [OpenReview](https://openreview.net/forum?id=H196sainb)

[3] C. Xing, D. Wang, C. Liu, and Y. Lin, "Normalized Word Embedding and
Orthogonal Transform for Bilingual Word Translation," in *Proceedings of
NAACL-HLT*, pp. 1006-1011, 2015.
[doi:10.3115/v1/N15-1104](https://aclanthology.org/N15-1104/)

[4] Facebook Research, "MUSE: Multilingual Unsupervised or Supervised Word
Embeddings." [GitHub repository](https://github.com/facebookresearch/MUSE)

[5] A. Joulin, P. Bojanowski, T. Mikolov, H. Jégou, and E. Grave, "Loss in
Translation: Learning Bilingual Word Mapping with a Retrieval Criterion," in
*Proceedings of EMNLP*, pp. 2979-2984, 2018.
[ACL Anthology](https://aclanthology.org/D18-1330/)
