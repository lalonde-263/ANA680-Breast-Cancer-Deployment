"""Flask educational demonstration of the trained breast cancer classifier."""
from flask import Flask, render_template, request, jsonify
from model_utils import FIELDS, load_model, predict

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024
model = load_model()

@app.route('/', methods=['GET', 'POST'])
def index():
    result = None
    error = None
    values = request.form if request.method == 'POST' else {}
    if request.method == 'POST':
        try:
            code = predict(model, values)
            result = f'{"Malignant" if code == 4 else "Benign"} (class {code})'
        except ValueError as exc:
            error = str(exc)
    return render_template('index.html', fields=FIELDS, values=values,
                           result=result, error=error), (400 if error else 200)

@app.get('/health')
def health():
    return jsonify(status='ok', model='XGBoost')

if __name__ == '__main__':
    app.run(host='127.0.0.1', port=5000, debug=False)
