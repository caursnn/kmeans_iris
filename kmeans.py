import pandas as pd
import random
import math
import numpy as np
from sklearn.model_selection import train_test_split
from collections import Counter

#Fazendo a leitura base
dados = pd.read_csv('iris.csv')

#Separando features e rótulos
X = dados.drop(columns=['species']).values
y = dados['species'].values  


#Separando treino e teste com balanceamento
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

#Função para dis euclidiana calculo
def distancia_euclidiana(p1, p2):
    return math.sqrt(sum((a - b) ** 2 for a, b in zip(p1, p2)))

#Iniciando centroides aleatoriamente
def inicializar_centroides(X, k):
    indices = random.sample(range(len(X)), k)
    return [X[i] for i in indices]

#Atribuir pontos ao cluster mais próximo
def atribuir_clusters(X, centroides):
    clusters = [
        min(range(len(centroides)), key=lambda i: distancia_euclidiana(ponto, centroides[i]))
        for ponto in X
    ]
    return clusters

#Atualização:Recalcular os centroides com base nos pontos atribuídos. 
def atualizar_centroides(X, clusters, k):
    return [
        np.mean([X[j] for j in range(len(X)) if clusters[j] == i], axis=0).tolist()
        if any(clusters[j] == i for j in range(len(X)))
        else random.choice(X)
        for i in range(k)
    ]

#Repetição sendo a implementação principal (pelo que entendi) 
def kmeans(X, k, max_iter=100):
    centroides = inicializar_centroides(X, k)
    for _ in range(max_iter):
        clusters = atribuir_clusters(X, centroides)
        novos_centroides = atualizar_centroides(X, clusters, k)
        if novos_centroides == centroides: break
        centroides = novos_centroides
    return clusters, centroides

#Execução: testando se está rodando certo com k-means
k = 3  # número de clusters

for nome, dados in [("treino", X_train), ("teste", X_test)]:
    clusters, centroides = kmeans(dados, k)
    print(f"\n{nome}:")
    print(f"clusters encontrados: {set(clusters)}")
    print(f"distribuição: {Counter(clusters)}")
    if nome == "treino":
        print(f"centroides finais: {centroides}")