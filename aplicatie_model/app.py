import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2' 
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0' 

import customtkinter as ctk
import tensorflow as tf
tf.get_logger().setLevel('ERROR')

from tkinter import filedialog, PhotoImage
from PIL import Image, ImageTk
import pandas as pd
import numpy as np
import sys

ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")

transitions = [
    ("(anul 1, semestrul 1) -> (anul 1, semestrul 2)", "model_1_1_to_1_2"),
    ("(anul 1, semestrul 2) -> (anul 2, semestrul 1)", "model_1_2_to_2_1"),
    ("(anul 2, semestrul 1) -> (anul 2, semestrul 2)", "model_2_1_to_2_2"),
    ("(anul 2, semestrul 2) -> (anul 3, semestrul 1)", "model_2_2_to_3_1"),
    ("(anul 3, semestrul 1) -> (anul 3, semestrul 2)", "model_3_1_to_3_2")
]

current_transition_folder = transitions[0][1]
model = None
scaler_X = None
encoder = None
input_columns = None

def resource_path(relative_path):
    if hasattr(sys, '_MEIPASS'):
        return os.path.join(sys._MEIPASS, relative_path)
    return os.path.join(os.path.abspath("."), relative_path)

def on_transition_change(choice):
    global current_transition_folder, model
    current_transition_folder = dict(transitions)[choice]
    model = None  

def load_model():
    global model, scaler_X, encoder, input_columns
    import joblib
    from tensorflow import keras

    folder_path = resource_path(current_transition_folder)
    model_path = os.path.join(folder_path, "model_bursa_absolvire.keras")
    scaler_path = os.path.join(folder_path, "scaler_X.pkl")
    encoder_path = os.path.join(folder_path, "encoder_X.pkl")
    input_columns_path = os.path.join(folder_path, "input_columns.txt")

    model = keras.models.load_model(model_path)
    scaler_X = joblib.load(scaler_path)
    encoder = joblib.load(encoder_path)
    with open(input_columns_path, encoding='utf-8-sig') as f:
        input_columns = [line.strip() for line in f]

def select_file():
    file_path = filedialog.askopenfilename(
        title="selectează fișierul .csv",
        filetypes=[("CSV files", "*.csv")]
    )
    if file_path:
        label_file.configure(text=file_path)
        process_file(file_path)

def process_file(input_file):
    global model, scaler_X, encoder, input_columns
    try:
        progress_bar.pack(pady=10)
        progress_bar.start()
        status_label.configure(text="se procesează fișierul...")
        root.update_idletasks()

        if model is None:
            status_label.configure(text="se încarcă modelul...")
            load_model()

        df = pd.read_csv(input_file, encoding='utf-8-sig')

        num_cols = ['Vârstă', 'MedieAbsolvire']
        cat_cols = ['Sex', 'Domiciliu', 'ProfilAnterior', 'FormăÎnvățământ']
        note_cols = [col for col in df.columns if "(S" in col]

        X_num = df[num_cols].copy().fillna(df[num_cols].median(numeric_only=True))
        X_cat = df[cat_cols].copy().ffill()
        X_notes = df[note_cols].copy().fillna(df[note_cols].median(numeric_only=True))

        X_cat_oh = pd.DataFrame(
            encoder.transform(X_cat),
            columns=encoder.get_feature_names_out(),
            index=df.index
        )

        X_full = pd.concat([X_num, X_cat_oh, X_notes], axis=1)
        X_full = X_full.reindex(columns=input_columns, fill_value=0)

        X_scaled = pd.DataFrame(
            scaler_X.transform(X_full),
            columns=input_columns,
            index=df.index
        )

        probs = model.predict(X_scaled, verbose=0)
        results = pd.DataFrame({
            "IDStudent": df["IDStudent"],
            "ProbabilitateBursa(%)": np.round(probs[:, 0] * 100, 2),
            "ProbabilitateAbsolvire(%)": np.round(probs[:, 1] * 100, 2)
        })

        results = results.sort_values(by="IDStudent").reset_index(drop=True)

        save_path = filedialog.asksaveasfilename(
            defaultextension=".xlsx",
            filetypes=[("Excel files", "*.xlsx")],
            title="salvează fișierul cu predicția"
        )

        progress_bar.stop()
        progress_bar.pack_forget()

        if save_path:
            from openpyxl import Workbook
            from openpyxl.styles import Font, Alignment, PatternFill
            from openpyxl.utils.dataframe import dataframe_to_rows

            wb = Workbook()
            ws = wb.active
            ws.title = "Predicții"

            for r_idx, row in enumerate(dataframe_to_rows(results, index=False, header=True), 1):
                for c_idx, value in enumerate(row, 1):
                    cell = ws.cell(row=r_idx, column=c_idx, value=value)

                    if r_idx == 1:
                        cell.font = Font(bold=True)
                        cell.alignment = Alignment(horizontal="center", vertical="center")
                        cell.fill = PatternFill(start_color="DDDDDD", end_color="DDDDDD", fill_type="solid")
                    else:
                        cell.alignment = Alignment(horizontal="center")

                        if c_idx == 2 and isinstance(value, (int, float)):
                            if value >= 80:
                                cell.fill = PatternFill(start_color="C6EFCE", end_color="C6EFCE", fill_type="solid")
                            elif value < 50:
                                cell.fill = PatternFill(start_color="FFC7CE", end_color="FFC7CE", fill_type="solid")

                        if c_idx == 3 and isinstance(value, (int, float)):
                            if value >= 80:
                                cell.fill = PatternFill(start_color="D9E1F2", end_color="D9E1F2", fill_type="solid")
                            elif value < 50:
                                cell.fill = PatternFill(start_color="FCE4D6", end_color="FCE4D6", fill_type="solid")

            for col in ws.columns:
                max_len = max(len(str(cell.value)) if cell.value else 0 for cell in col)
                ws.column_dimensions[col[0].column_letter].width = max_len + 2

            wb.save(save_path)
            status_label.configure(text=f"predicțiile au fost salvate în:\n{save_path}")
        else:
            status_label.configure(text="salvarea a fost anulată.")
        
    except Exception as e:
        progress_bar.stop()
        progress_bar.pack_forget()
        status_label.configure(text=f"eroare: {e}")

root = ctk.CTk()
root.title("studentxyz: bursă + absolvire")
root.geometry("400x320")
root.resizable(False, False)

icon_path = resource_path("icon.png") 
icon_image = PhotoImage(file=icon_path)
root.iconphoto(False, icon_image)

label_title = ctk.CTkLabel(
    root,
    text="selectează un fișier .csv pentru predicție :",
    font=ctk.CTkFont(size=18, weight="bold")
)
label_title.pack(pady=(25, 5))

transition_menu = ctk.CTkOptionMenu(
    root,
    values=[label for label, _ in transitions],
    command=on_transition_change,
    width=360,
    height=40,
    fg_color="#2196F3",
    button_color="#2196F3",
    button_hover_color="#1976C2",
    text_color="black",
    font=ctk.CTkFont(size=15)
)
transition_menu.set(transitions[0][0])
transition_menu.pack(pady=(5, 10))

btn_select = ctk.CTkButton(
    root,
    text="selectează fișier .csv",
    command=select_file,
    corner_radius=12,
    fg_color="#99FF99",
    hover_color="#7ACA7A",
    text_color="black",
    font=ctk.CTkFont(size=15),
    width=360,
    height=40
)
btn_select.pack(pady=10)

label_file = ctk.CTkLabel(
    root,
    text="niciun fișier selectat",
    font=ctk.CTkFont(size=14),
    wraplength=380,
    justify="center"
)
label_file.pack(pady=5)

progress_bar = ctk.CTkProgressBar(root, width=300, mode="indeterminate")
progress_bar.set(0)
progress_bar.pack_forget()

status_label = ctk.CTkLabel(
    root,
    text="",
    text_color="white",
    font=ctk.CTkFont(size=14),
    wraplength=380,
    justify="center"
)
status_label.pack(pady=(5, 0))

root.mainloop()

