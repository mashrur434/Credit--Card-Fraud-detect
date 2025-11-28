from flask import Flask, render_template, request,jsonify
import pandas as pd
import pickle
from imblearn.over_sampling import SMOTE


import os

import numpy as np




app = Flask(__name__)
data=pd.read_csv('Cleaned_data.csv')



# Load your trained model
model = pickle.load(open('RFModel.pkl', 'rb'))



@app.route('/')
def home():
     return jsonify({"message": "API is running. Use /predict with POST method."})
    
    


       
@app.route('/predict', methods=['POST'])
def predict():
    try:
       
       data = request.json
       Distance = float(data.get('distance_from_home'))
       transaction = float(data.get('distance_from_last_transaction'))
       purchase = float(data.get('ratio_to_median_purchase_price'))
       retailer = data.get('repeat_retailer')
       chip= data.get('used_chip')
       pin = data.get('used_pin_number')
       online =data.get('online_order')
       
       
       
       
       
       
       
       

       

       

       features = pd.DataFrame([[Distance,
             transaction,purchase, retailer, chip,pin,online
            
            ]], columns=[
            'distance_from_home','distance_from_last_transaction', 'ratio_to_median_purchase_price', 'repeat_retailer', 'used_chip',
             'used_pin_number','online_order'])
             
               

       threshold = 0.5
       probability = model.predict_proba(features)[0][1]

       prediction_raw = 1 if probability > threshold else 0

       
# ✅ Do NOT encode manually
       
        # ✅ Let model pipeline handle encoding
       


        # Convert prediction to readable result
       result = {
    "prediction_raw": prediction_raw,
    "probability": probability,
    "prediction_text": "✅ Clear.Okay ,He is honest" if prediction_raw == 0 
                       else "Alert,He is a Fraud. "}

       return jsonify(result)

    except Exception as e:
        return jsonify({"error": str(e)}), 400
    
if __name__ == '__main__':
    app.run(host='0.0.0.0', port=int(os.environ.get('PORT', 5000)), debug=False)

       
       

















       


