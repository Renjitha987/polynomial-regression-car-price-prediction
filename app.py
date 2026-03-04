from flask import Flask, redirect, render_template, request, session
import pickle
import numpy as np

app = Flask(__name__)
app.secret_key = "mysecretkey123"

poly, model = pickle.load(open("model.pkl","rb"))

# HOME PAGE
@app.route("/")
def home():
    return render_template("home.html")


# LOGIN PAGE
@app.route("/login", methods=["GET","POST"])
def login():

    if request.method == "POST":

        username = request.form["username"]
        password = request.form["password"]

        if username == "admin" and password == "1234":
            session["user"] = username
            return redirect("/predict_page")

        else:
            return "Invalid Login"

    return render_template("login.html")


# REGISTER PAGE
@app.route("/register", methods=["GET","POST"])
def register():

    if request.method == "POST":
        username = request.form["username"]
        email = request.form["email"]
        password = request.form["password"]

        # After registration redirect to login
        return redirect("/login")

    return render_template("register.html")


# PREDICTION PAGE (FORM PAGE)
@app.route("/predict_page")
def predict_page():

    if "user" not in session:
        return redirect("/login")

    return render_template("index.html")


# PREDICT RESULT
@app.route("/predict", methods=["POST"])
def predict():

    kms_driven = float(request.form["kms_driven"])

    X = np.array([[kms_driven]])

    X_poly = poly.transform(X)

    prediction = model.predict(X_poly)[0]

    return render_template(
        "index.html",
        prediction_text=f"Predicted Selling Price: {prediction:.2f}"
    )


# LOGOUT
@app.route("/logout")
def logout():
    session.pop("user", None)
    return redirect("/")


if __name__ == "__main__":
    app.run(debug=True)