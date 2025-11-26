from flask import Flask, render_template, request, redirect, session, url_for
import csv
import os
from datetime import datetime
from werkzeug.security import generate_password_hash, check_password_hash
import pickle
import numpy as np
import pandas as pd

app = Flask(__name__)
app.secret_key = "super_clave_segura"

# -------------------------------
# Archivos
# -------------------------------
USERS_FILE = "users.csv"
HISTORIAL_FILE = "historial.csv"
MODEL_FILE = "modelo.pkl"

# -------------------------------
# Crear users.csv si no existe
# -------------------------------
if not os.path.exists(USERS_FILE):
    with open(USERS_FILE, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["usuario", "clave", "rol"])

# -------------------------------
# Crear historial.csv si no existe
# -------------------------------
if not os.path.exists(HISTORIAL_FILE):
    with open(HISTORIAL_FILE, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["Nombre", "Edad", "Sexo", "Resultado", "Riesgo", "Fecha"])

# -------------------------------
# Cargar modelo
# -------------------------------
model = None
if os.path.exists(MODEL_FILE):
    try:
        with open(MODEL_FILE, "rb") as f:
            model = pickle.load(f)
    except Exception as e:
        print("Error cargando modelo:", e)


# -------------------------------
# Decoradores
# -------------------------------
def login_required(f):
    def wrapper(*args, **kwargs):
        if "usuario" not in session:
            return redirect("/login")
        return f(*args, **kwargs)
    wrapper.__name__ = f.__name__
    return wrapper


def admin_required(f):
    def wrapper(*args, **kwargs):
        if "usuario" not in session or session.get("rol") != "admin":
            return redirect("/login")
        return f(*args, **kwargs)
    wrapper.__name__ = f.__name__
    return wrapper


# ======================================================
#   🚀 RUTA PRINCIPAL / → SIEMPRE VA A LOGIN
# ======================================================
@app.route("/")
def home():
    # Si NO hay sesión → ir a login
    if "usuario" not in session:
        return redirect("/login")
    
    # Si ya hay sesión → ir al formulario
    return redirect("/formulario")


# ======================================================
#   REGISTRO
# ======================================================
@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        usuario = request.form["usuario"].strip()
        clave = request.form["clave"]

        # Verificar si existe
        with open(USERS_FILE, "r", encoding="utf-8") as f:
            reader = csv.reader(f)
            next(reader)
            for row in reader:
                if row[0] == usuario:
                    return render_template("register.html",
                                           mensaje="El usuario ya existe")

        # Guardar usuario con rol normal
        with open(USERS_FILE, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            hash_clave = generate_password_hash(clave)
            writer.writerow([usuario, hash_clave, "usuario"])

        return redirect("/login")

    return render_template("register.html")


# ======================================================
#   LOGIN
# ======================================================
@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        usuario = request.form["usuario"]
        clave = request.form["clave"]

        with open(USERS_FILE, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                if row["usuario"] == usuario and check_password_hash(row["clave"], clave):
                    session["usuario"] = usuario
                    session["rol"] = row["rol"]
                    return redirect("/formulario")

        return render_template("login.html", error="Credenciales incorrectas")

    return render_template("login.html")


# ======================================================
#   LOGOUT
# ======================================================
@app.route("/logout")
def logout():
    session.clear()
    return redirect("/login")


# ======================================================
#   FORMULARIO PRINCIPAL
# ======================================================
@app.route("/formulario")
@login_required
def formulario():
    return render_template("index.html",
                           usuario=session.get("usuario"),
                           rol=session.get("rol"))


# ======================================================
#   PREDICCIÓN
# ======================================================
@app.route("/predict", methods=["POST"])
@login_required
def predict():
    if model is None:
        return render_template("index.html", prediction="Error: modelo no cargado", riesgo=0)

    try:
        nombre = request.form.get("Nombre", "Paciente")

        features = [
            float(request.form["Edad"]),
            float(request.form["Sexo"]),
            float(request.form["TipoDolorPecho"]),
            float(request.form["PresionArterial"]),
            float(request.form["Colesterol"]),
            float(request.form["AzucarAlta"]),
            float(request.form["ECG"]),
            float(request.form["FrecuenciaMax"]),
            float(request.form["AnginaEjercicio"]),
            float(request.form["DepST"]),
            float(request.form["PendienteST"]),
            float(request.form["FlujoCoronario"])
        ]

        prediction = model.predict([features])[0]

        # Riesgo con predict_proba
        riesgo = 0
        if hasattr(model, "predict_proba"):
            proba = model.predict_proba([features])[0]
            riesgo = int(round(proba[1] * 100))
        else:
            riesgo = 80 if prediction == 1 else 20

        texto = "Alta probabilidad de enfermedad cardíaca" if prediction == 1 else "Baja probabilidad de enfermedad cardíaca"

        sexo = "Hombre" if request.form["Sexo"] == "1" else "Mujer"

        # Guardar historial
        with open(HISTORIAL_FILE, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([
                nombre,
                request.form["Edad"],
                sexo,
                texto,
                f"{riesgo}%",
                datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            ])

        return render_template("index.html",
                               prediction=f"{nombre}: {texto}",
                               riesgo=riesgo)

    except Exception as e:
        return render_template("index.html", prediction=f"Error: {e}", riesgo=0)


# ======================================================
#   HISTORIAL
# ======================================================
@app.route("/historial")
@login_required
def historial():
    registros = []

    with open(HISTORIAL_FILE, "r", encoding="utf-8") as f:
        reader = csv.reader(f)
        next(reader)
        for row in reader:
            registros.append(row)

    return render_template("historial.html", registros=registros)


# ======================================================
#   DASHBOARD (solo admin)
# ======================================================
@app.route("/dashboard")
@admin_required
def dashboard():
    df = pd.read_csv(HISTORIAL_FILE)

    if df.empty:
        datos = {
            "hombres": 0, "mujeres": 0,
            "alto_riesgo": 0, "bajo_riesgo": 0,
            "lista_edades": [], "fechas": [], "fechas_contador": []
        }
        return render_template("dashboard.html",
                               datos=datos,
                               total_pacientes=0,
                               promedio_edad=0,
                               riesgo_alto=0,
                               riesgo_bajo=0)

    total_pacientes = len(df)
    promedio_edad = int(df["Edad"].astype(int).mean())
    riesgo_alto = len(df[df["Resultado"].str.contains("Alta")])
    riesgo_bajo = len(df[df["Resultado"].str.contains("Baja")])
    hombres = len(df[df["Sexo"] == "Hombre"])
    mujeres = len(df[df["Sexo"] == "Mujer"])
    lista_edades = df["Edad"].astype(int).tolist()

    fechas = df["Fecha"].tolist()
    fechas_contador = list(range(1, len(fechas) + 1))

    datos = {
        "hombres": hombres,
        "mujeres": mujeres,
        "alto_riesgo": riesgo_alto,
        "bajo_riesgo": riesgo_bajo,
        "lista_edades": lista_edades,
        "fechas": fechas,
        "fechas_contador": fechas_contador
    }

    return render_template("dashboard.html",
                           datos=datos,
                           total_pacientes=total_pacientes,
                           promedio_edad=promedio_edad,
                           riesgo_alto=riesgo_alto,
                           riesgo_bajo=riesgo_bajo)


# ======================================================
#   EJECUCIÓN
# ======================================================
if __name__ == "__main__":
    app.run(debug=True)
