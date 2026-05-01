import pandas as pd
import matplotlib.pyplot as plt


df = pd.read_csv('/Users/ghoutibk/Downloads/dataset_projet_depression.csv')

#print(df.head(5))
#print(df.info())
#print(df.dtypes)
#print(df.isnull().sum())
#print(df.duplicated())

df.drop(['state','comments','Timestamp', 'anonymity', 'Country', 'tech_company', 'mental_vs_physical', 'care_options', 'seek_help', 'mental_health_interview', 'phys_health_interview'], axis=1, inplace=True)
df['self_employed'] = df['self_employed'].fillna(df['self_employed'].mode()[0])
df['work_interfere'] = df['work_interfere'].fillna(df['work_interfere'].mode()[0])
print(df.isnull().sum())
#print(df['Gender'].unique())

def normaliser_genre(valeur):
    valeur = str(valeur).lower().strip()

    female = [
        'female', 'f', 'woman', 'cis female', 'trans-female',
        'trans woman', 'female (trans)', 'female (cis)',
        'cis-female/femme', 'femake', 'femail']
    
    male = [
        'male', 'm', 'man', 'cis male', 'cis man', 'male (cis)',
        'male-ish', 'maile', 'mal', 'msle', 'mail', 'malr',
        'make', 'guy (-ish) ^_^', 'male leaning androgynous',
        'something kinda male?']

    if valeur in female:
        return 'Female'
    elif valeur in male:
        return 'Male'
    else:
        return 'Other'

print(df.info())

df['Gender'] = df['Gender'].apply(normaliser_genre)
#print(df['Age'].min())
#print(df['Age'].max())

df = df[(df['Age'] >= 15) & (df['Age'] <= 85)] 


print(df['Age'].min())
print(df['Age'].max())

from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
df['Age'] = scaler.fit_transform(df[['Age']])

from sklearn.preprocessing import LabelEncoder

encoder = LabelEncoder()

cols = ['Gender','self_employed','family_history','treatment','work_interfere','no_employees','remote_work','wellness_program',
              'coworkers', 'supervisor', 'benefits', 'leave', 'mental_health_consequence',
              'phys_health_consequence', 'coworkers', 'supervisor', 'obs_consequence']

for col in cols:
        df[col] = encoder.fit_transform(df[col])

