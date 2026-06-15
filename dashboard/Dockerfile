# dashboard/Dockerfile
FROM python:3.9-slim

WORKDIR /app

# Copia os requisitos e instala as dependências
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copia o restante do código do dashboard
COPY . .

# Expõe a porta padrão do Streamlit
EXPOSE 8501

# Comando para iniciar o Streamlit
CMD sh -c "streamlit run app.py --server.port=${PORT:-8501} --server.address=0.0.0.0"