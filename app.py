import pickle
from pathlib import Path
from flask import Flask,request,app,jsonify,url_for,render_template
import numpy as np
import pandas as pd






app = Flask(__name__)
# Loaad the model

# regmodel = pickle.loads(open('linreg_california.pkl','rb'))

MODEL_PATH = Path(__file__).with_name("linreg_california.pkl")
with open(MODEL_PATH, "rb") as f:
    regmodel = pickle.load(f)

scalar=pickle.load(open('scaling.pkl','rb'))

# import pickle

# with open('linreg_california.pkl', 'rb') as f:
#     regmodel = pickle.load(f)   



@app.route('/')
def home():
    return render_template('home.html')


@app.route('/predict_api',methods=["POST"])
def predict_api():
    data=request.json['data']
    print(data)
    print(np.array(list(data.values())).reshape(1,-1))
    new_data=scalar.transform(np.array(list(data.values())).reshape(1,-1))
    output=regmodel.predict(new_data)
    print(output[0])
    return jsonify(output[0])


if __name__=="__main__":
    app.run(debug=True)

