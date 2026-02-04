import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.metrics import r2_score

data = pd.read_csv(r"C:\Users\Akash\OneDrive\Documents\Project\House prediction\Bengaluru_House_Data.csv")

data.drop(columns=['area_type','society','availability', 'balcony'], inplace=True)  #DROPPING UNNECESSARY COLUMNS

#Filling the null values

data['location'] = data['location'].fillna("Sarjapur Road")
data['size']= data['size'].fillna('2 BHK')
data['bath']= data['bath'].fillna(data['bath'].median())
data['size']= data['size'].str.split().str.get(0).astype(int)

def convertRange(x):
    temp = x.split('-')
    if len(temp) == 2:
        return (float(temp[0]) + float(temp[1]))/2
    try:
        return float(x)
    except:
        return None
    
data['total_sqft'] = data['total_sqft'].apply(convertRange)
data['total_sqft']= data['total_sqft'].fillna(data['total_sqft'].mean())
data['PPS'] = data['price']*1000 / data['total_sqft']
data['location']=data['location'].apply(lambda x : x.strip())
location_count = data['location'].value_counts()
location_count_10 = location_count[location_count<10]
data['location']= data['location'].apply(lambda x: "other" if x in location_count_10 else x)

#outliers remove krna h ab

data = data[((data['total_sqft']/data['size']) >= 300)]

def remove_outliers_sqft(df):
    df_output = pd.DataFrame()
    for key, subdf in df.groupby('location'):
        m = np.mean(subdf.PPS)

        st = np.std(subdf.PPS)

        gen_df = subdf[(subdf.PPS> (m-st)) & (subdf.PPS <= (m+st))]
        df_output = pd.concat([df_output,gen_df],ignore_index =True)
    return df_output
data = remove_outliers_sqft(data)

def bhk_outlier_remover(df):
    exclude_indices = np.array([])
    for location, location_df in df.groupby('location'):
        bhk_stats = {}
        for bhk, bhk_df in location_df.groupby('size'):
            bhk_stats[bhk] = {
            'mean': np.mean(bhk_df.PPS),
            'std': np.std(bhk_df.PPS),
            'count': bhk_df.shape[0]}

        for bhk, bhk_df in location_df.groupby('size'):
            stats = bhk_stats.get(bhk-1)
            if stats and stats['count']>5:
                exclude_indices = np.append(exclude_indices, bhk_df[bhk_df.PPS<(stats['mean'])].index.values)
    return df.drop(exclude_indices, axis='index' )
data = bhk_outlier_remover(data)

data.drop('PPS', axis=1,inplace=True)


''''****************************************************************************'''
'''Training the Model'''


X = data.drop(columns=['price'])
y= data['price']

X_train, X_test, y_train, y_test = train_test_split(X,y, test_size=0.2, random_state=0)

column_trans = ColumnTransformer([('encoder', OneHotEncoder(handle_unknown='ignore', sparse_output=False), ['location'])], remainder='passthrough')
scaler= StandardScaler()
model = LinearRegression()
pipe = make_pipeline(column_trans, scaler, model)

pipe.fit(X_train,y_train)
predict = pipe.predict(X_test)
r2_score(y_test,predict)


def predict_price(location, size, total_sqft, bath):
    input_data = pd.DataFrame([[location, size, total_sqft, bath]], 
                              columns=['location', 'size', 'total_sqft', 'bath'])
    predicted_price = pipe.predict(input_data)[0]
    print(f"\n🏠 Estimated Price for {size} BHK in {location}: ₹{predicted_price:.2f} Lakhs")

# --- User Interaction ---
print("Enter the following details to predict house price:")
user_location = input("Location: ")
user_bhk = int(input("Number of Bedrooms (BHK): "))
user_sqft = float(input("Total Area (sqft): "))
user_bath = int(input("Number of Bathrooms: "))

predict_price(user_location, user_bhk, user_sqft, user_bath)

print ("The R2 score of this model is ", r2_score(y_test,predict))
