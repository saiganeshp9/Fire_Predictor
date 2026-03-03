import pickle
from flask import Flask,request,render_template
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

application = Flask(__name__)
app = application

ridge_model = pickle.load(open('models/ridge.pkl','rb'))
standard_scaler = pickle.load(open('models/scaler.pkl','rb'))

# Columns used by the model (after correlation filtering and encoding)
# These match the columns used during training
MODEL_COLUMNS = ['Temperature', 'RH', 'Ws', 'Rain', 'FFMC', 'DMC', 'ISI', 'Classes', 'Region']


@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict',methods=['GET','POST'])
def predict_datapoint():
    if request.method == 'POST':
        try:
            # Collect input values in the same order as MODEL_COLUMNS
            input_dict = {}
            
            for col in MODEL_COLUMNS:
                value = request.form.get(col)
                if not value or value == '':
                    return render_template('home.html', result=f"Error: {col} is required")
                
                try:
                    # Convert to float
                    input_dict[col] = float(value)
                except ValueError:
                    return render_template('home.html', result=f"Error: {col} must be a number, got '{value}'")
            
            # Create a DataFrame to ensure correct column order and format
            input_df = pd.DataFrame([input_dict], columns=MODEL_COLUMNS)
            
            # Scale the input data using the standard scaler
            scaled_data = standard_scaler.transform(input_df)
            
            # Make prediction using the ridge model
            prediction = ridge_model.predict(scaled_data)
            
            # Format the result nicely
            result_value = round(prediction[0], 2)
            return render_template('home.html', result=result_value)
        except Exception as e:
            return render_template('home.html', result=f"Error: {str(e)}")
    else:
        return render_template('home.html')   
     
if __name__ == '__main__':
    application.run(host='0.0.0.0', port=5000)