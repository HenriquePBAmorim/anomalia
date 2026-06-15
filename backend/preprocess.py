import pandas as pd

def apply_feature_engineering(data: dict):
    df = pd.DataFrame([data])
    
    # Feature Engineering (idêntico ao Colab)
    df['Temp_Diff'] = df['Process_temperature_K'] - df['Air_temperature_K']
    df['Power_Approx'] = df['Rotational_speed_rpm'] * df['Torque_Nm']
    df['Overstrain_Metric'] = df['Torque_Nm'] * df['Tool_wear_min']
    
    # Reordenando para bater com o X do treinamento
    expected_columns = [
        'Air temperature [K]', 'Process temperature [K]', 'Rotational speed [rpm]',
        'Torque [Nm]', 'Tool wear [min]', 'Temp_Diff', 'Power_Approx',
        'Overstrain_Metric', 'Type_H', 'Type_L', 'Type_M'
    ]
    
    # Renomeando de volta para os nomes do treinamento
    df = df.rename(columns={
        'Air_temperature_K': 'Air temperature [K]',
        'Process_temperature_K': 'Process temperature [K]',
        'Rotational_speed_rpm': 'Rotational speed [rpm]',
        'Torque_Nm': 'Torque [Nm]',
        'Tool_wear_min': 'Tool wear [min]'
    })
    
    return df[expected_columns]