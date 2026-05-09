import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import string 
import re
import nltk
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer
from sklearn.naive_bayes import MultinomialNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import warnings

warnings.filterwarnings("ignore")
nltk.download('stopwords')
nltk.download('wordnet')

#Lectura del archivo
msg = pd.read_csv('spam_ham.csv',sep=';', encoding='latin-1')

# Quitar columnas no deseadas si existen
msg.drop(['Unnamed : 2', 'Unnamed : 3', 'Unnamed : 4'], axis=1, inplace=True, errors='ignore')

# Aceptar diferentes nombres de columnas para asegurar que el DataFrame tenga las columnas 'label' y 'text'
msg.rename(columns={'v1': 'label', 'v2': 'text', 'Label': 'label', 'SMS_TEXT': 'text'}, inplace=True)

if 'text' not in msg.columns:
    raise ValueError("No se encontro la columna 'text' en el dataset.")

# Normalizar texto para evitar errores con valores NaN
msg['text'] = msg['text'].fillna('').astype(str).str.strip()

print("\n DataFrame despues de la limpieza:")
print(msg.head())

#Mapping Labels

msg['label'] = (
    msg['label']
    .astype(str)
    .str.strip()
    .str.replace('"', '', regex=False)
    .str.lower()
    .map({'ham': 0, 'spam': 1})
)

if msg['label'].isna().any():
    raise ValueError("Se encontraron etiquetas no validas en la columna 'label'.")

print("\nEtiquetas mapeadas correctamente. Ejemplo de datos:")
print(msg.head())

#Distribucion de las etiquetas en un grafico de barras
sns.countplot(x='label', data=msg)
plt.title('Distribución de Ham y Spam')
plt.xlabel('Etiqueta')
plt.ylabel('Frecuencia')
plt.show()

#Descripcion estadistica de las etiquetas
print("\nDescripcion estadistica de las etiquetas:")
print(msg.groupby('label').describe())

conteos = msg['label'].value_counts()
ham_total = int(conteos.get(0, 0))
spam_total = int(conteos.get(1, 0))
ham_unicos = msg.loc[msg['label'] == 0, 'text'].nunique()
spam_unicos = msg.loc[msg['label'] == 1, 'text'].nunique()
print(f"\nSe tienen {ham_total} ham ({ham_unicos} unicos) y {spam_total} spam ({spam_unicos} unicos).")

#Eliminar los mensajes duplicados
msg.drop_duplicates(inplace=True)

conteos = msg['label'].value_counts()
ham_total = int(conteos.get(0, 0))
spam_total = int(conteos.get(1, 0))
print(f"\nDespues de eliminar duplicados, se tienen {len(msg)} mensajes. De los cuales:  {ham_total} son ham y {spam_total} son spam")


#Agregar una columna con la longitud del mensaje
msg['length'] = msg['text'].str.len()
print("\nDataFrame con la nueva columna 'length':")
print(msg.head())

#Descripcion estadistica de la longitud de los mensajes
print("\nDescripcion estadistica de los mensajes ham:")
print(msg[msg['label'] == 0].describe(include='all'))

sns.histplot(data=msg[msg['label'] == 0], x='length', bins=30, kde=False)
plt.title('Distribucion de longitud - HAM')
plt.xlabel('Longitud del mensaje')
plt.ylabel('Frecuencia')
plt.show()

print("\nDescripcion estadistica de los mensajes spam:")
print(msg[msg['label'] == 1].describe(include='all'))

sns.histplot(data=msg[msg['label'] == 1], x='length', bins=30, kde=False)
plt.title('Distribucion de longitud - SPAM')
plt.xlabel('Longitud del mensaje')
plt.ylabel('Frecuencia')
plt.show()