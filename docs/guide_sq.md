# Udhëzues për ta kuptuar dhe prezantuar projektin

Tema mbetet **Cross-Lingual Word Embeddings for Albanian-English Semantic
Alignment**. Qëllimi është që një fjalë shqipe të afrohet me përkthimin e saj
anglisht në hapësirën e vektorëve.

## Çfarë futet dhe çfarë del?

Futet një fjalë, për shembull `aeroport`. Dalin pesë kandidatë anglisht.
Sistemi rendit fjalë nga fjalori; nuk përkthen fjali. Pa një fjali nuk mund
ta dallojë gjithmonë kuptimin e synuar të një fjale shumëkuptimëshe.

Përdorim dy lloje të dhënash. fastText jep për secilën fjalë një vektor me
300 numra. MUSE jep çifte shqip–anglisht për ta mësuar lidhjen ndërmjet dy
hapësirave dhe për ta vlerësuar. Ne nuk e trajnojmë fastText nga fillimi.

## Si ecën puna?

1. Shkarkohen vektorët dhe fjalorët.
2. Normalizohet shkrimi dhe kontrollohen çiftet që kanë vektorë në të dy gjuhët.
3. Një pjesë e fjalëve të train ndahet për validation.
4. Nga çiftet e train mësohet matrica W, e cila e zhvendos vektorin shqip
   në hapësirën anglisht.
5. Kandidatët anglisht renditen me cosine ose CSLS.
6. Validation zgjedh konfigurimin; pastaj modeli ritrajnohet me gjithë train.
7. Testi mat sa përkthime të listuara gjenden në vendin e parë ose në pesëshen e parë.

Fjalët shqipe të train dhe test nuk mbivendosen. Në validation, të gjitha
përkthimet e së njëjtës fjalë qëndrojnë bashkë. Kjo shmang rastin ku modeli
e sheh fjalën gjatë trajnimit dhe më pas vlerësohet përsëri për të.

## Çfarë bëjnë metodat?

**Procrustes** gjen një matricë W që i afron çiftet e njohura. Kufizimi
ortogonal ruan marrëdhëniet gjeometrike ndërmjet vektorëve shqip. Në kod,
`learn_orthogonal_mapping` përdor SVD mbi `X.T @ Y`.

**RCSLS** fillon nga W e Procrustes dhe e përmirëson sipas një objektivi që
merr parasysh edhe kandidatët konkurrues. Për këtë projekt përdoren hapi 25
dhe 10 përditësime, të zgjedhura nga validation në eksperimentin fillestar.

**Cosine** mat sa afër janë drejtimet e dy vektorëve. **CSLS** e korrigjon
rezultatin për fjalët që dalin afër shumë fjalëve të tjera. Një fjalë që del
shpesh si kandidate nuk është domosdoshmërisht përkthimi i duhur.

**Bonusi i shkrimit identik** shton 0.4 vetëm te kandidati që shkruhet njësoj
me fjalën shqipe pas normalizimit. Krahasimi përdor vetëm tekstin e dy fjalëve,
jo përgjigjen e saktë të testit. Për shembull, një emër mund të ruajë të njëjtin
shkrim në të dy gjuhët. Rregulli mund edhe të gabojë kur dy forma identike
kanë kuptime të ndryshme.

```python
scores = 2 * cosine_scores - candidate_density
if source_word in english_index:
    scores[english_index[source_word]] += bonus
```

Ky është sinjal shtesë mbi embeddings. Nuk është provë që W është bërë më
e mirë. Nuk identifikon fjalë me origjinë latine dhe nuk shpërblen shkrime
vetëm të përafërta, si `aeroport` dhe `airport`.

**Qendërzimi** u provua si alternativë: normalizim L2, zbritje e mesatares
së gjuhës dhe normalizim përsëri. Validation nuk e zgjodhi. Modeli final
prandaj ruan përgatitjen fillestare të vektorëve.

## Si lexohen rezultatet?

- P@1 = 62.67%: për këtë pjesë të fjalëve, kandidati i parë
  është një prej përkthimeve të listuara.
- P@5 = 79.43%: të paktën një përkthim i listuar gjendet
  brenda pesë kandidatëve.
- MRR = 0.7019: mesatarja e `1/rank`. Një përgjigje në
  vendin e parë jep 1, në të dytin 0.5 dhe në të pestin 0.2.

Kërkimi bëhet mes 99,982 kandidatëve anglisht. Testohen 1,468 fjalë shqipe.
32 fjalë të tjera kanë vektor shqip, por nuk kanë më asnjë përgjigje anglisht
brenda fjalorit të mbajtur. Duke i numëruar si gabime, P@1 bëhet
61.33% për 1,500 fjalët fillestare.

RCSLS + CSLS pa bonus arrin 44.28% P@1. Rritja deri te
62.67% vjen nga sinjali i shkrimit. Këto dy rezultate duhen
paraqitur bashkë gjatë mbrojtjes.

## Në çfarë rendi ta lexojmë kodin?

| Skedari | Çfarë të kuptoni |
|---|---|
| `src/text.py` | Si normalizohet një fjalë |
| `src/embedding_loader.py` | Si lexohet tokeni dhe vektori me 300 koordinata |
| `src/preprocessing.py` | Si formohen X, Y dhe grupet e përgjigjeve |
| `src/alignment.py` | Normalizimi dhe formula e Procrustes |
| `src/rcsls.py` | Objektivi, gradienti dhe përditësimi i W |
| `src/evaluation.py` | CSLS, bonusi dhe llogaritja e rankut |
| `scripts/improve_alignment.py` | Si lidhen hapat dhe zgjidhet modeli |
| `scripts/translate.py` | Si përdoret modeli i ruajtur për një fjalë të re |

Filloni nga rrjedha në `improve_alignment.py`; pastaj ndiqni funksionet në
`src/`. Skriptet e tjera mbajnë krahasimet dhe kontrollet e eksperimentit.

## Komandat për demonstrim

```powershell
python -m scripts.reproduce --skip-download
python -m pytest -q
python -m scripts.translate aeroport acidi mishi altlink
```

Komanda e parë supozon që të dhënat janë shkarkuar. Për një instalim të ri,
shihni README. Modeli final ruhet te `models/selected_model.npz`.

## Pyetje që duhet të mund t'i shpjegojmë

**Pse nuk i krahasojmë direkt dy vektorët fastText?** Hapësirat janë trajnuar
veçmas dhe koordinatat e tyre nuk kanë domosdoshmërisht të njëjtin orientim.
W mëson lidhjen duke përdorur çiftet e njohura.

**Pse nuk mjafton vetëm train?** Një metodë mund ta ulë gabimin e trajnimit
pa i renditur më mirë fjalët e tjera. Validation përdoret për zgjedhje; test
për raportim.

**Pse rezultati në validation është më i lartë?** Validation merret nga
brezi i train, kurse testi zyrtar nga një brez tjetër frekuence. Kjo është
një shpjegim i mundshëm, jo një shkak i provuar vetëm nga këto shifra.

**A e kemi zgjidhur përkthimin e shqipes?** Kemi vlerësuar gjetjen e
përkthimeve të fjalëve në një benchmark. Për fjali, dialekte ose fusha të tjera
duhen të dhëna dhe vlerësime të tjera.

**Cili është kufizimi kryesor i eksperimentit të ri?** U projektua pasi
rezultatet e benchmark-ut ishin parë. Konfigurimi i ri zgjidhet në validation,
por kjo nuk e kthen testin në një test të ri të pavarur. Edhe kufiri i hershëm
i fjalorit ishte zgjedhur pjesërisht duke parë mbulimin e testit.
