# Anticipez les besoins en consommations de bâtiments

Vous travaillez en tant que Data Scientist pour la ville de Seattle. 

Pour atteindre son objectif de ville neutre en émissions de carbone en 2050, 
votre équipe s’intéresse de près à la **consommation et aux émissions des bâtiments
non destinés à l’habitation.**
  
Des relevés minutieux ont été effectués par les agents de la ville en 2016. 
Voici les données et leur source. 
Ces relevés sont coûteux à obtenir, et à partir de ceux déjà réalisés, 
**vous voulez tenter de prédire les émissions de CO2 et la consommation totale 
d’énergie de bâtiments non destinés à l’habitation pour lesquels elles n’ont 
pas encore été mesurées.**
 
Votre prédiction se basera sur les données structurelles des bâtiments 
(taille et usage des bâtiments, date de construction, situation géographique, ...).

- [Source des données](https://data.seattle.gov/Built-Environment/Building-Energy-Benchmarking-Data-2015-Present/teqw-tu6e/about_data)
- [2016_Building_Energy_Benchmarking.csv](https://s3.eu-west-1.amazonaws.com/course.oc-static.com/projects/Data_Scientist_P4/2016_Building_Energy_Benchmarking.csv)
- [P3_template_modelistation_supervisee_data_scientist.ipynb](https://s3.eu-west-1.amazonaws.com/course.oc-static.com/projects/1047_Data+Scientist+ML/P3_DSML_1047/P3_template_modelistation_supervisee_data_scientist.ipynb)




## Etape 1

### Colonnes
```
 #   Column                           Non-Null Count  Dtype  
---  ------                           --------------  -----  
 0   OSEBuildingID                    3376 non-null   int64  
 1   DataYear                         3376 non-null   int64  
 2   BuildingType                     3376 non-null   object 
 3   PrimaryPropertyType              3376 non-null   object 
 4   PropertyName                     3376 non-null   object 
 5   Address                          3376 non-null   object 
 6   City                             3376 non-null   object 
 7   State                            3376 non-null   object 
 8   ZipCode                          3360 non-null   float64
 9   TaxParcelIdentificationNumber    3376 non-null   object 
 10  CouncilDistrictCode              3376 non-null   int64  
 11  Neighborhood                     3376 non-null   object 
 12  Latitude                         3376 non-null   float64
 13  Longitude                        3376 non-null   float64
 14  YearBuilt                        3376 non-null   int64  
 15  NumberofBuildings                3368 non-null   float64
 16  NumberofFloors                   3376 non-null   int64  
 17  PropertyGFATotal                 3376 non-null   int64  
 18  PropertyGFAParking               3376 non-null   int64  
 19  PropertyGFABuilding(s)           3376 non-null   int64  
 20  ListOfAllPropertyUseTypes        3367 non-null   object 
 21  LargestPropertyUseType           3356 non-null   object 
 22  LargestPropertyUseTypeGFA        3356 non-null   float64
 23  SecondLargestPropertyUseType     1679 non-null   object 
 24  SecondLargestPropertyUseTypeGFA  1679 non-null   float64
 25  ThirdLargestPropertyUseType      596 non-null    object 
 26  ThirdLargestPropertyUseTypeGFA   596 non-null    float64
 27  YearsENERGYSTARCertified         119 non-null    object 
 28  ENERGYSTARScore                  2533 non-null   float64
 29  SiteEUI(kBtu/sf)                 3369 non-null   float64
 30  SiteEUIWN(kBtu/sf)               3370 non-null   float64
 31  SourceEUI(kBtu/sf)               3367 non-null   float64
 32  SourceEUIWN(kBtu/sf)             3367 non-null   float64
 33  SiteEnergyUse(kBtu)              3371 non-null   float64
 34  SiteEnergyUseWN(kBtu)            3370 non-null   float64
 35  SteamUse(kBtu)                   3367 non-null   float64
 36  Electricity(kWh)                 3367 non-null   float64
 37  Electricity(kBtu)                3367 non-null   float64
 38  NaturalGas(therms)               3367 non-null   float64
 39  NaturalGas(kBtu)                 3367 non-null   float64
 40  DefaultData                      3376 non-null   bool   
 41  Comments                         0 non-null      float64
 42  ComplianceStatus                 3376 non-null   object 
 43  Outlier                          32 non-null     object 
 44  TotalGHGEmissions                3367 non-null   float64
 45  GHGEmissionsIntensity            3367 non-null   float64
dtypes: bool(1), float64(22), int64(8), object(15)
```

### Recommandations  
#### Bien lire tout d’abord l'énoncé pour se restreindre uniquement aux types pertinents de bâtiments.
  + bâtiments non destinés à l’habitation

```
BuildingType
NonResidential          1450
Multifamily LR (1-4)    1002
Multifamily MR (5-9)     572
Multifamily HR (10+)     109
Nonresidential COS        82
Campus                    24
SPS-District K-12         23
Nonresidential WA          1
```

#### Identifier les colonnes qui peuvent aider à repérer des bâtiments aberrants ou peu pertinents.
  + Outlier
  + DefaultData

#### Il y a plusieurs colonnes candidates pouvant être une target de votre modèle. Il faut en choisir une pour tout le reste du projet.
```
36  Electricity(kWh)                 3367 non-null   float64
38  NaturalGas(therms)               3367 non-null   float64
44  TotalGHGEmissions                3367 non-null   float64
```

#### Le libellé et le contenu de certaines colonnes vous aidera à comprendre pourquoi certaines valeurs manquantes existent et ce que vous devez en faire.
  + Outlier : à voir pour supprimer les High 
  + DefaultData : à jeter (on ne sait pas ce qui est donné par défaut)
  + ComplianceStatus = Missing Data (batiments à prédire)

#### Identifier et supprimer des bâtiments avec des valeurs de features incohérentes.

#### Autre
- Bien choisir le type de graphique en fonction des features que vous voulez comparer (quanti vs quanti, quanti vs quali, quali vs quali, etc.).
- Conserver une trace du nombre de lignes avant et après un filtrage/nettoyage de la donnée.


### Résultats

Batiments supprimés :
```python
mask = (
    df['ListOfAllPropertyUseTypes'].notna() &
    df['ListOfAllPropertyUseTypes'].str.contains('Multifamily Housing')
)
df = df[~mask]
df = df[df['PrimaryPropertyType'] != 'Low-Rise Multifamily']
df = df[df['PrimaryPropertyType'] != 'Senior Care Community']

Nb avant : 3263
Nb apres : 1529
Nb supprimes : 1734
```

Colonnes cibles :
```python
[
    'Electricity(kWh)',   # target consommation d’énergie
    'NaturalGas(therms)', # peut être utilisé pour recalculer les émissions de CO2 avec Electricity(kWh)
    'TotalGHGEmissions'   # target émissions de CO2
]
```

Batiments à prédire :

```python
mask = (
        ((df['Electricity(kWh)']== 0) | (df['Electricity(kWh)'].isna())) 
        & (df['ComplianceStatus'] == 'Missing Data'))
display(df.loc[mask,'BuildingType'].value_counts())
df.loc[mask,columns]

BuildingType
SPS-District K-12    6
NonResidential       1
Name: count, dtype: int64
```

- BuildingType = SPS-District K-12
- PrimaryPropertyType = K-12 School	
- PropertyGFAParking = 0
- NumberofBuildings = 1

valeurs 'Electricity(kWh)' nulles 

```python
mask = df['Electricity(kWh)'].isna()
display(df.loc[mask,'BuildingType'].value_counts())

BuildingType
Multifamily LR (1-4)    7
NonResidential          2
Name: count, dtype: int64

display(df.loc[mask,'ComplianceStatus'].value_counts())

ComplianceStatus
Non-Compliant    5
Compliant        4
Name: count, dtype: int64
```