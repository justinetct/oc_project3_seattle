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

Pour vous inspirer, ou comprendre l'esprit recherché dans une analyse exploratoire : https://www.kaggle.com/code/pmarcelino/comprehensive-data-exploration-with-python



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
  + ComplianceStatus

#### Il y a plusieurs colonnes candidates pouvant être une target de votre modèle. Il faut en choisir une pour tout le reste du projet.
```
36  SiteEnergyUse(kBtu)              3367 non-null   float64
44  TotalGHGEmissions                3367 non-null   float64
```

#### Identifier et supprimer des bâtiments avec des valeurs de features incohérentes.

- Outlier

#### Autre
- Bien choisir le type de graphique en fonction des features que vous voulez comparer (quanti vs quanti, quanti vs quali, quali vs quali, etc.).
- Conserver une trace du nombre de lignes avant et après un filtrage/nettoyage de la donnée.


# Feature Engineering

```python
def age_batiment(row):
    return 2016 - row['YearBuilt']

def electricite(row):
    return row['Electricity(kBtu)'] > 0

def gaz(row):
    return row['NaturalGas(kBtu)'] > 0

def proportion_surface(row):
    return row['PropertyGFABuilding(s)'] / row['PropertyGFATotal'] * 100

df['Age'] = df.apply(age_batiment, axis=1)
df['has_electricity'] = df.apply(electricite, axis=1)
df['has_gaz'] = df.apply(gaz, axis=1)
df['BuildingGFAProp'] = df.apply(proportion_surface, axis=1)
```

# Encodage

```python
for col_to_encode in ["PrimaryPropertyType","Neighborhood"]:
    df = encode_one_hot(df,col_to_encode)
    df = encode_label(df,col_to_encode)
```


# Modelisation
## Test de modèles

```python
cols_label_enc = ['primarypropertytype_encoded','neighborhood_encoded']
cols_onehot_enc = [col for col in df.columns if "_is_" in col]

features_test = {
    "label_enc" : ['CouncilDistrictCode','Latitude', 'Longitude', 'NumberofBuildings',
                   'PropertyGFATotal', 'Age', 'has_gaz', 'BuildingGFAProp'] + cols_label_enc,
    "onehot_enc" : ['CouncilDistrictCode','Latitude', 'Longitude', 'NumberofBuildings',
                    'PropertyGFATotal', 'Age', 'has_gaz', 'BuildingGFAProp'] + cols_onehot_enc,
}

results = []

for model_name in ['dummy','linear','ridge','random_forest','svr','gradientboosting','xgboost']:
    for features in ["label_enc","onehot_enc"]:
        for scaler_name in ["","std","minmax"]:
            res = launch_regressor(
                model_name=model_name,
                scaler_name=scaler_name,
                features=features,
                target=target
            )
            results.append(res)

results_df = pd.DataFrame(results)
```


```
                                   SiteEnergyUse(kBtu)                                    
┏━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━┳━━━━━━━━━┳━━━━━━━━━━┳━━━━━━━━━━━━━┳━━━━━━━━━━━━┓
┃      Modèle      ┃  Features  ┃ Scaling ┃ Métrique ┃ Score Train ┃ Score Test ┃
┡━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━╇━━━━━━━━━╇━━━━━━━━━━╇━━━━━━━━━━━━━╇━━━━━━━━━━━━┩
│  DummyRegressor  │ label_enc  │   std   │       r2 │        0.00 │      -0.00 │
│  DummyRegressor  │ label_enc  │   std   │      mae │       7.94M │      9.25M │
│  DummyRegressor  │ label_enc  │   std   │     rmse │      18.24M │     22.98M │
│                  │            │         │          │             │            │
│  DummyRegressor  │ onehot_enc │   std   │       r2 │        0.00 │      -0.00 │
│  DummyRegressor  │ onehot_enc │   std   │      mae │       7.94M │      9.25M │
│  DummyRegressor  │ onehot_enc │   std   │     rmse │      18.24M │     22.98M │
│                  │            │         │          │             │            │
│ LinearRegression │ label_enc  │   std   │       r2 │        0.48 │       0.42 │
│ LinearRegression │ label_enc  │   std   │      mae │       5.06M │      5.19M │
│ LinearRegression │ label_enc  │   std   │     rmse │      13.86M │     14.00M │
│                  │            │         │          │             │            │
│ LinearRegression │ onehot_enc │   std   │       r2 │        0.66 │       0.62 │
│ LinearRegression │ onehot_enc │   std   │      mae │       4.38M │      4.57M │
│ LinearRegression │ onehot_enc │   std   │     rmse │      11.18M │     11.16M │
│                  │            │         │          │             │            │
│ gradientboosting │ onehot_enc │   std   │       r2 │        0.94 │       0.63 │
│ gradientboosting │ onehot_enc │   std   │      mae │       2.43M │      3.89M │
│ gradientboosting │ onehot_enc │   std   │     rmse │       4.63M │     11.12M │
│                  │            │         │          │             │            │
└──────────────────┴────────────┴─────────┴──────────┴─────────────┴────────────┘


                                   TotalGHGEmissions                                    
┏━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━┳━━━━━━━━━┳━━━━━━━━━━┳━━━━━━━━━━━━━┳━━━━━━━━━━━━┓
┃      Modèle      ┃  Features  ┃ Scaling ┃ Métrique ┃ Score Train ┃ Score Test ┃
┡━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━╇━━━━━━━━━╇━━━━━━━━━━╇━━━━━━━━━━━━━╇━━━━━━━━━━━━┩
│  DummyRegressor  │ label_enc  │   std   │       r2 │        0.00 │      -0.00 │
│  DummyRegressor  │ label_enc  │   std   │      mae │      180.79 │     227.96 │
│  DummyRegressor  │ label_enc  │   std   │     rmse │      505.77 │     862.50 │
│                  │            │         │          │             │            │
│  DummyRegressor  │ onehot_enc │   std   │       r2 │        0.00 │      -0.00 │
│  DummyRegressor  │ onehot_enc │   std   │      mae │      180.79 │     227.96 │
│  DummyRegressor  │ onehot_enc │   std   │     rmse │      505.77 │     862.50 │
│                  │            │         │          │             │            │
│ LinearRegression │ label_enc  │   std   │       r2 │        0.31 │      -0.03 │
│ LinearRegression │ label_enc  │   std   │      mae │      171.95 │     177.94 │
│ LinearRegression │ label_enc  │   std   │     rmse │      488.96 │     497.77 │
│                  │            │         │          │             │            │
│ LinearRegression │ onehot_enc │   std   │       r2 │        0.63 │       0.42 │
│ LinearRegression │ onehot_enc │   std   │      mae │      140.16 │     147.83 │
│ LinearRegression │ onehot_enc │   std   │     rmse │      357.17 │     372.56 │
│                  │            │         │          │             │            │
│ gradientboosting │ onehot_enc │   std   │       r2 │        0.96 │       0.63 │
│ gradientboosting │ onehot_enc │   std   │      mae │       64.01 │     107.86 │
│ gradientboosting │ onehot_enc │   std   │     rmse │      116.25 │     306.25 │
│                  │            │         │          │             │            │
└──────────────────┴────────────┴─────────┴──────────┴─────────────┴────────────┘
```

## Tunnning

```python
X = df[features_test["onehot_enc"]].copy()
y = df[target].values

#Scaling
scaler = StandardScaler()
X[cols_to_scale] = scaler.fit_transform(X[cols_to_scale])

# GridSearch
param_grid = {
    "n_estimators": [200,300,400,500,800],
    "learning_rate": [0.005,0.01,0.02,0.05,0.1],
    "max_depth": [1, 2, 3, 4],
}

gbr = GradientBoostingRegressor(random_state=33)
grid = GridSearchCV(
    estimator=gbr,
    param_grid=param_grid,
    cv=5,
    scoring="r2",
    n_jobs=-1,
    verbose=0,
)
grid.fit(X, y)

print("Best params:", grid.best_params_)
print("Best GBR CV score:", grid.best_score_)

# split train/test pour eval finale
X_train, X_test, y_train, y_test = train_test_split(
    X, y, train_size=0.8, random_state=33
)

best_gbr = GradientBoostingRegressor(
    **grid.best_params_,
    random_state=33
)
best_gbr.fit(X_train, y_train)
y_pred = best_gbr.predict(X_test)

print("----"*20)
print("Scores test :")
print("  R²   :", r2_score(y_test, y_pred))
print("  MAE  :", mean_absolute_error(y_test, y_pred))
print("  RMSE :", np.sqrt(mean_squared_error(y_test, y_pred)))
```

Résultats

```bash
# SiteEnergyUse(kBtu) 
Best params: {'learning_rate': 0.02, 'max_depth': 2, 'n_estimators': 400}
Best GBR CV score: 0.5169439641895931
--------------------------------------------------------------------------------
Scores test :
  R²   : 0.7659417109546212
  MAE  : 4534394.742811753
  RMSE : 11096325.366141735

# TotalGHGEmissions
Best params: {'learning_rate': 0.02, 'max_depth': 2, 'n_estimators': 800}
Best GBR CV score: 0.5883644621217042
--------------------------------------------------------------------------------
Scores test :
  R²   : 0.7953221986604377
  MAE  : 126.28216167349572
  RMSE : 389.59517207667466

```