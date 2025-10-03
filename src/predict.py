
import joblib
import os

def main():
    base_path = os.path.dirname(os.path.abspath(__file__))  

    nb_model_path = os.path.join(base_path, "nb_model.pkl")
    svm_model_path = os.path.join(base_path, "svm_model.pkl")
    vectorizer_path = os.path.join(base_path, "vectorizer.pkl")

    # Kontrollo nëse ekzistojnë file
    if not (os.path.exists(nb_model_path) and os.path.exists(svm_model_path) and os.path.exists(vectorizer_path)):
        print("❌ Gabim: Modelet ose vectorizer nuk u gjetën. Sigurohu që ke ekzekutuar train_model.py.")
        return

    # Ngarko modelet 
    nb_model = joblib.load(nb_model_path)
    svm_model = joblib.load(svm_model_path)
    vectorizer = joblib.load(vectorizer_path)

    print("✅ Modelet (Naive Bayes + SVM) dhe vectorizer u ngarkuan me sukses!")
    print("Shkruaj një tekst për ta klasifikuar (ose 'exit' për të dalë):")

    while True:
        user_input = input("\n> ")
        if user_input.lower() in ["exit", "dalje", "quit"]:
            print("👋 Dalje nga programi.")
            break

       
        X_input = vectorizer.transform([user_input])

        # Parashiko me të dy modelet
        prediction_nb = nb_model.predict(X_input)[0]
        prediction_svm = svm_model.predict(X_input)[0]

        print(f"🔮 Naive Bayes thotë: {prediction_nb}")
        print(f"⚡ SVM thotë: {prediction_svm}")

if __name__ == "__main__":
    main()
