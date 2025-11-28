# deteccao_humano.py

import cv2
import sys

# 1. Definições de Arquivo
# O arquivo XML é o modelo pré-treinado para detectar faces.
# CERTIFIQUE-SE de que este arquivo esteja no mesmo diretório!
arquivo_cascade = 'haarcascade_frontalface_default.xml'
# Imagem de entrada: altere para o nome da sua imagem de teste
arquivo_imagem = 'metallica.jpg' 

# 2. Carregar o Modelo
# Cria um objeto CascadeClassifier e carrega o classificador Haar.
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + arquivo_cascade)

# 3. Carregar a Imagem
imagem = cv2.imread(arquivo_imagem)

# Verifica se a imagem foi carregada corretamente
if imagem is None:
    print(f"Erro: Não foi possível carregar a imagem '{arquivo_imagem}'.")
sys.exit()

# 4. Pré-processamento
imagem_cinza = cv2.cvtColor(imagem, cv2.COLOR_BGR2GRAY)

# 5. Detecção de Faces
# Detecta faces na imagem cinza.
# Argumentos importantes:
# - scaleFactor: Em quanto a imagem é reduzida em cada escala. (1.1 = 10% menor a cada passo)
# - minNeighbors: Quantos vizinhos cada retângulo candidato deve ter para ser considerado uma face.
faces = face_cascade.detectMultiScale(
    imagem_cinza,
    scaleFactor=1.1,
    minNeighbors=5,
    minSize=(30, 30) # Tamanho mínimo do objeto a ser detectado
)

# 6. Desenhar Caixas Delimitadoras 
print(f"Encontradas {len(faces)} pessoas na imagem.")

# O loop 'faces' contém as coordenadas (x, y, largura, altura) de cada face detectada
for (x, y, w, h) in faces:
    # Desenha um retângulo na imagem original
    # Argumentos: (imagem, ponto inicial, ponto final, cor BGR, espessura)
    cv2.rectangle(imagem, (x, y), (x+w, y+h), (255, 0, 0), 2) # Cor Azul

# ele exibe o resultado
cv2.imshow('Detecção de Pessoas (Faces)', imagem)

# Espera por uma tecla ser pressionada
cv2.waitKey(0) 

# Fecha todas as janelas do OpenCV
cv2.destroyAllWindows()