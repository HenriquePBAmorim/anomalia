import streamlit as st
import requests
import pandas as pd
import plotly.express as px
import os

# Configuração da Página
st.set_page_config(page_title="Detecção de Anomalias", layout="wide")

API_URL = os.getenv("API_URL", "http://backend:8000")

# --- CACHE DO DATASET PARA PERFORMANCE ---
@st.cache_data
def load_data():
    try:
        # Lê o arquivo que você colou na pasta dashboard
        df = pd.read_csv("ai4i2020.csv")
        return df
    except FileNotFoundError:
        st.error("⚠️ Arquivo 'ai4i2020.csv' não encontrado na pasta do dashboard. Por favor, adicione-o para ver as análises históricas.")
        return pd.DataFrame()

df = load_data()

# --- NAVEGAÇÃO LATERAL ---
st.sidebar.title("Navegação Acadêmica")
st.sidebar.markdown("Trabalho de Mineração de Dados")
page = st.sidebar.radio("Selecione o Módulo:", [
    "1. Visão Geral e Dataset", 
    "2. Análise Exploratória (EDA)", 
    "3. Registros Anômalos e Filtros", 
    "4. Simulador Online (API)",
    "5. Conclusão"
])

# ==========================================
# PÁGINA 1: VISÃO GERAL (Atende: Descrição, Dataset e Algoritmo)
# ==========================================
if page == "1. Visão Geral e Dataset":
    st.title("Manutenção Preditiva Industrial")
    
    st.header("Descrição do Projeto")
    st.write("""
    Este projeto acadêmico tem como objetivo a construção de uma solução completa de Machine Learning Não Supervisionado 
    para a **Detecção de Anomalias** em equipamentos industriais (fresadoras). A meta é antecipar falhas de equipamento 
    antes que ocorram, otimizando custos e tempo de inatividade.
    """)
    
    col1, col2 = st.columns(2)
    with col1:
        st.header("Algoritmo Utilizado")
        st.info("""
        **Rede Neural Autoencoder (Deep Learning)**
        - **Abordagem:** Não Supervisionada.
        - **Funcionamento:** O modelo foi treinado exclusivamente com dados normais (máquina operando de forma saudável). 
        Ele aprende a comprimir e reconstruir essas leis físicas. Quando dados anômalos entram no sistema, 
        a rede falha em reconstruí-los, gerando um alto **Erro de Reconstrução (MSE)**. Se esse erro ultrapassa o Threshold 
        calculado dinamicamente, a anomalia é detectada.
        """)
        
    with col2:
        st.header("Informações sobre o Dataset")
        st.write("""
        **AI4I 2020 Predictive Maintenance Dataset**
        - **Origem:** UCI Machine Learning Repository.
        - **Registros:** 10.000 instâncias de telemetria.
        - **Atributos:** Temperaturas (Ar e Processo), Rotação, Torque e Desgaste da Ferramenta.
        - **Qualidade do Produto:** Tipos L (Low), M (Medium) e H (High).
        """)

# ==========================================
# PÁGINA 2: EDA (Atende: Gráficos da Análise Exploratória)
# ==========================================
elif page == "2. Análise Exploratória (EDA)":
    st.title("Análise Exploratória de Dados (EDA)")
    
    if not df.empty:
        st.write("Amostra dos dados brutos:")
        st.dataframe(df.head())
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Relação Físico-Mecânica (Rotação x Torque)")
            # Gráfico de Dispersão interativo
            fig_scatter = px.scatter(df, x='Rotational speed [rpm]', y='Torque [Nm]', 
                                     color=df['Machine failure'].astype(str),
                                     color_discrete_sequence=['#1f77b4', '#d62728'],
                                     labels={'color': 'Falha (1=Sim, 0=Não)'},
                                     opacity=0.6)
            st.plotly_chart(fig_scatter, use_container_width=True)
            st.caption("Nota-se que as anomalias (em vermelho) tendem a se agrupar nas extremidades da relação inversamente proporcional entre Rotação e Torque (potência extrema).")
            
        with col2:
            st.subheader("Distribuição do Desgaste da Ferramenta")
            # Histograma interativo
            fig_hist = px.histogram(df, x="Tool wear [min]", color="Type", nbins=40, barmode="overlay")
            st.plotly_chart(fig_hist, use_container_width=True)
            st.caption("Distribuição do desgaste em minutos agrupado pela qualidade do produto que estava sendo usinado.")

# ==========================================
# PÁGINA 3: ANOMALIAS E FILTROS (Atende: Tabela, Filtros e Quantidade)
# ==========================================
elif page == "3. Registros Anômalos e Filtros":
    st.title("Detecção Histórica e Filtros de Análise")
    
    if not df.empty:
        # Área de Filtros Interativos
        st.header("Filtros para Análise")
        col1, col2, col3 = st.columns(3)
        
        with col1:
            filtro_tipo = st.multiselect("Qualidade do Produto (Type):", options=df['Type'].unique(), default=df['Type'].unique())
        with col2:
            limite_desgaste = st.slider("Desgaste Mínimo da Ferramenta [min]:", min_value=0, max_value=250, value=0)
        with col3:
            limite_torque = st.slider("Torque Mínimo [Nm]:", min_value=0, max_value=80, value=0)
        
        # Aplicação dos filtros no dataframe
        df_filtrado = df[
            (df['Type'].isin(filtro_tipo)) & 
            (df['Tool wear [min]'] >= limite_desgaste) & 
            (df['Torque [Nm]'] >= limite_torque)
        ]
        
        # Separando os anômalos
        df_anomalos = df_filtrado[df_filtrado['Machine failure'] == 1]
        df_normais = df_filtrado[df_filtrado['Machine failure'] == 0]
        
        st.markdown("---")
        
        # Métricas de Quantidade
        st.subheader("Quantidade de Anomalias Detectadas (no escopo filtrado)")
        metrica1, metrica2, metrica3 = st.columns(3)
        metrica1.metric(label="Total de Registros (Filtro)", value=len(df_filtrado))
        metrica2.metric(label="Registros Normais", value=len(df_normais))
        metrica3.metric(label="🚨 Registros Anômalos", value=len(df_anomalos))
        
        # Tabela de Anomalias
        st.subheader("Tabela de Registros Anômalos")
        if not df_anomalos.empty:
            # Selecionando colunas mais importantes para o relatório
            colunas_exibicao = ['UDI', 'Type', 'Air temperature [K]', 'Process temperature [K]', 'Rotational speed [rpm]', 'Torque [Nm]', 'Tool wear [min]', 'Machine failure']
            st.dataframe(df_anomalos[colunas_exibicao], use_container_width=True)
            st.caption("Esta tabela apresenta as falhas efetivas registradas no equipamento, que o modelo de Autoencoder aprende a separar computando o Error de Reconstrução.")
        else:
            st.success("Nenhuma anomalia encontrada para os filtros selecionados.")

# ==========================================
# PÁGINA 4: SIMULADOR (Mantém a API em tempo real)
# ==========================================
elif page == "4. Simulador Online (API)":
    st.title("Simulador de Sensores em Tempo Real")
    st.write("Insira os parâmetros abaixo. O Dashboard enviará os dados via JSON para a API FastAPI testar o modelo em produção.")
    
    col1, col2 = st.columns(2)
    with col1:
        air_temp = st.number_input("Air temperature [K]", value=298.0)
        process_temp = st.number_input("Process temperature [K]", value=308.0)
        rpm = st.number_input("Rotational speed [rpm]", value=1500.0)
    with col2:
        torque = st.number_input("Torque [Nm]", value=40.0)
        tool_wear = st.number_input("Tool wear [min]", value=100.0)
        type_prod = st.selectbox("Product Type", ["L", "M", "H"])
        
    if st.button("Analisar Status na API", type="primary"):
        payload = {
            "Air_temperature_K": air_temp,
            "Process_temperature_K": process_temp,
            "Rotational_speed_rpm": rpm,
            "Torque_Nm": torque,
            "Tool_wear_min": tool_wear,
            "Type_L": 1 if type_prod == "L" else 0,
            "Type_M": 1 if type_prod == "M" else 0,
            "Type_H": 1 if type_prod == "H" else 0,
        }
        
        try:
            response = requests.post(f"{API_URL}/predict", json=payload)
            data = response.json()
            
            if data["anomalia"]:
                st.error(f"⚠️ ANOMALIA DETECTADA! A combinação de parâmetros quebrou o padrão físico aprendido.")
                st.write(f"**Score de Erro:** {data['score']:.4f}")
                st.write(f"**Threshold de Segurança:** {data['threshold']:.4f}")
            else:
                st.success(f"✅ Máquina operando normalmente.")
                st.write(f"**Score de Erro:** {data['score']:.4f}")
                
        except Exception as e:
            st.error("Erro ao conectar com a API. Verifique se o backend está rodando.")

# ==========================================
# PÁGINA 5: CONCLUSÃO
# ==========================================
elif page == "5. Conclusão":
    st.title("Conclusão do Estudo")
    st.write("""
    ### Interpretação Prática e Aplicações Reais
    
    A utilização de algoritmos não supervisionados, como o **Autoencoder**, provou-se altamente eficaz para o contexto 
    de manutenção preditiva industrial. Diferente de modelos clássicos de classificação que dependem de bancos de dados gigantescos 
    com exemplos de máquinas quebrando (o que é custoso e raro na vida real), o Autoencoder exige apenas dados do maquinário 
    funcionando perfeitamente.
    
    Durante o projeto, identificamos que:
    1. A maioria das anomalias concentra-se no desequilíbrio entre Torque e Rotação (Potência excessiva) e no alto Desgaste da Ferramenta.
    2. A arquitetura construída no Google Colab foi comutada com sucesso para uma API FastAPI, permitindo escalabilidade.
    3. O monitoramento contínuo (representado por este Dashboard) permite agendar manutenções apenas quando o limite 
    físico real (Threshold) é violado, reduzindo desperdícios com manutenções precoces e quebras imprevistas.
    """)