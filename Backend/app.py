from flask import Flask, request, jsonify
from utils.predictor import predict
from utils.solution import get_solution

app = Flask(__name__)

@app.route('/predict', methods=['POST'])
def predict_api():
    file = request.files['file']
    path = "temp.jpg"
    file.save(path)

    disease = predict(path)
    solution = get_solution(disease)

    return jsonify({
        "disease": disease,
        "solution": solution
    })

if __name__ == "__main__":
    app.run(debug=True)