import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, RobustScaler
from sklearn.impute import SimpleImputer
from tensorflow import keras
from tensorflow.keras import layers, callbacks
import joblib
import os

students = pd.read_csv("students.csv", encoding='utf-8-sig')
notes = pd.read_csv("note.csv", encoding='utf-8-sig')

def train_transition_model(an_studiu_start, sem_start, an_studiu_target, sem_target):
    print(f"Antrenare model pentru ({an_studiu_start}, {sem_start}) -> ({an_studiu_target}, {sem_target})")

    notes['Disciplină'] = notes['Disciplină'] + ' (S' + notes['Semestru'].astype(str) + ')'
    sem_in = notes[(notes['AnStudiu'] == an_studiu_start) & (notes['Semestru'] == sem_start)]
    input_notes = sem_in.pivot(index='IDStudent', columns='Disciplină', values='Notă').reset_index()

    threshold = 0.05
    valid_input_notes = input_notes.loc[:, input_notes.notna().mean() > threshold]

    profile_cols = ['IDStudent', 'Sex', 'Vârstă', 'Domiciliu', 'ProfilAnterior', 'MedieAbsolvire', 'FormăÎnvățământ']
    profile = students[profile_cols]
    input_df = pd.merge(profile, valid_input_notes, on='IDStudent')

    students['AreBursaMerit'] = (students['TipBursă'] == 'Merit').astype(int)
    target = students[['IDStudent', 'AreBursaMerit', 'Absolvent']]
    
    data = pd.merge(input_df, target, on='IDStudent')

    X = data.drop(columns=['IDStudent', 'AreBursaMerit', 'Absolvent'])
    y = data[['AreBursaMerit', 'Absolvent']]

    num_cols = ['Vârstă', 'MedieAbsolvire']
    cat_cols = ['Sex', 'Domiciliu', 'ProfilAnterior', 'FormăÎnvățământ']
    note_cols = [col for col in X.columns if col not in num_cols + cat_cols]

    imp_num = SimpleImputer(strategy='median')
    imp_cat = SimpleImputer(strategy='most_frequent')

    X_num = pd.DataFrame(imp_num.fit_transform(X[num_cols]), columns=num_cols)
    X_cat = pd.DataFrame(imp_cat.fit_transform(X[cat_cols]), columns=cat_cols)
    X_notes = X[note_cols].fillna(X[note_cols].median(numeric_only=True))

    encoder = OneHotEncoder(handle_unknown='ignore', sparse_output=False)
    X_cat_oh = pd.DataFrame(encoder.fit_transform(X_cat), columns=encoder.get_feature_names_out(), index=X.index)

    X_final = pd.concat([X_num, X_cat_oh, X_notes], axis=1)

    scaler_X = RobustScaler()
    X_scaled = pd.DataFrame(scaler_X.fit_transform(X_final), columns=X_final.columns, index=X.index)

    X_train, X_valid, y_train, y_valid = train_test_split(X_scaled, y, train_size=0.8, random_state=0)

    model = keras.Sequential([
        layers.Input(shape=[X_train.shape[1]]),
        layers.Dense(64, activation='relu'),
        layers.Dropout(0.3),
        layers.Dense(32, activation='relu'),
        layers.Dropout(0.3),
        layers.Dense(2, activation='sigmoid')
    ])

    model.compile(
        optimizer='adam',
        loss='binary_crossentropy',
        metrics=['binary_accuracy']
    )

    early_stop = callbacks.EarlyStopping(
        patience=20,
        min_delta=0.001,
        restore_best_weights=True
    )

    history = model.fit(
        X_train, y_train,
        validation_data=(X_valid, y_valid),
        epochs=500,
        batch_size=256,
        callbacks=[early_stop],
        verbose=0
    )

    print(f"Model ({an_studiu_start}, {sem_start}) -> ({an_studiu_target}, {sem_target}) | val_loss: {history.history['val_loss'][-1]:.4f} | val_accuracy: {max(history.history['val_binary_accuracy']):.4f}")

    folder = f"model_{an_studiu_start}_{sem_start}_to_{an_studiu_target}_{sem_target}"
    os.makedirs(folder, exist_ok=True)
    model.save(os.path.join(folder, "model_bursa_absolvire.keras"))
    joblib.dump(scaler_X, os.path.join(folder, "scaler_X.pkl"))
    joblib.dump(encoder, os.path.join(folder, "encoder_X.pkl"))
    with open(os.path.join(folder, "input_columns.txt"), "w", encoding='utf-8-sig') as f:
        for col in X_final.columns:
            f.write(col + "\n")

transitions = [
    ((1,1), (1,2)),
    ((1,2), (2,1)),
    ((2,1), (2,2)),
    ((2,2), (3,1)),
    ((3,1), (3,2)),
]

for start, end in transitions:
    train_transition_model(start[0], start[1], end[0], end[1])