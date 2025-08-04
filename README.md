# studentxyz: predicție bursă + abandon școlar (tensorflow)

<p>
  <img src="studentxyz.svg" alt="studentxyz" width="400"/>
</p>

acest proiect folosește un model tensorflow de clasificare pentru a estima șansele de obținere a bursei și riscul de abandon școlar pentru studenți, pe baza datelor academice.  
proiectul a fost dezvoltat ca o componentă pentru viitoarea integrare în platforma studentxyz.com.

## structură

```
studentxyz-ml-predictor/
├── README.md           
├── input_batch.csv        
├── predictie.xlsx           
├── /antrenare_model/      
│   ├── script.py          
│   ├── students.csv       
│   └── note.csv
│   └── /model_*/   
│       ├── model_bursa_absolvire.keras
│       ├── scaler_X.pkl
│       ├── encoder_X.pkl
│       └── input_columns.txt         
└── /aplicatie_model/     
    ├── app.py        
    ├── icon.png 
    └── /model_*/   
        ├── model_bursa_absolvire.keras
        ├── scaler_X.pkl
        ├── encoder_X.pkl
        └── input_columns.txt
```

## cerințe

- python 3.8+
- windows/macos/linux

## dependențe

```bash
pip install tensorflow pandas numpy customtkinter scikit-learn matplotlib joblib openpyxl pillow
```

## utilizare

din folderul `/aplicatie_model`, rulezi `app.py` cu comanda:
```bash
python app.py
```
aceasta va deschide o interfață grafică (gui)

alegi tranziția academică din dropdown:
- (anul 1, sem 1) -> (anul 1, sem 2)
- (anul 1, sem 2) -> (anul 2, sem 1)
- (anul 2, sem 1) -> (anul 2, sem 2)
- (anul 2, sem 2) -> (anul 3, sem 1)
- (anul 3, sem 1) -> (anul 3, sem 2)

încărcarea datelor:
- click pe **"selectează fișier .csv"**
- alegi fișierul cu datele studenților
- fișierul csv trebuie să conțină următoarele coloane:

| coloană | tip | descriere | exemplu |
|---------|-----|-----------|---------|
| `IDStudent` | int | identificator unic | 12345 |
| `Sex` | str | genul studentului | M/F |
| `Vârstă` | int | vârsta la care a început studiile | 20 |
| `Domiciliu` | str | mediul de proveniență | Urban/Rural |
| `ProfilAnterior` | str | profilul din liceu | Real, Uman, etc. |
| `MedieAbsolvire` | float | media de absolvire liceu | 8.5 |
| `FormăÎnvățământ` | str | forma de învățământ | IF, ID |
| `[Disciplină] (S[Nr])` | float | note pe discipline | Matematică (S1): 9.0 |

aplicația va procesa datele și va salva predicțiile la locația aleasă de tine într-un fișier `.xlsx`

## exemple de rezultate

```
IDStudent | ProbabilitateBursa(%) | ProbabilitateAbsolvire(%)
----------|----------------------|-------------------------
12345     | 85.3                 | 92.1
12346     | 23.7                 | 67.4
12347     | 91.2                 | 89.8
```

## licență

acest proiect este dezvoltat pentru uz educațional și de cercetare în cadrul platformei studentxyz.com.

*dezvoltat de alexandru-mihai toboșaru în cadrul studentxyz* 

