from flask import Flask, render_template, request
import pickle


# Load the trained model and vectorizer
model = pickle.load(open("model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

app = Flask(__name__)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if request.method == 'POST':
        email_text = request.form['email_text']
        
        # Transform text using the vectorizer
        email_vectorized = vectorizer.transform([email_text])
        
        # Predict using the model
        prediction = model.predict(email_vectorized)[0]
        
        result = "Spam" if prediction == 1 else "Not Spam"
        return render_template('result.html', prediction=result)

if __name__ == '__main__':
    app.run(debug=True)


