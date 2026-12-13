# app.py

from pathlib import Path

import streamlit as st
import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt

TEST_DATA_PATH = Path(__file__).resolve().parent / "cars_test.csv"

st.set_page_config(
    page_title="Прогноз стоимости автомобилей",
    page_icon="🚗",
    layout="wide"
)

# Загрузка модели
@st.cache_resource
def load_model():
    with open("model.pickle", "rb") as file:
        return pickle.load(file)

bundle = load_model()

model = bundle["model"]
scaler = bundle["scaler"]
encoder = bundle.get("encoder", bundle["ohe"])
real_features = bundle["real_features"]
cat_features = bundle["cat_features"]
ohe_columns = bundle.get("ohe_columns")
if ohe_columns is None:
    ohe_columns = list(encoder.get_feature_names_out(cat_features))


@st.cache_data
def load_test_data():
    return pd.read_csv(TEST_DATA_PATH)


st.title("🚗 Прогноз стоимости автомобилей")
st.write(
    "Интерактивное приложение для анализа данных "
    "и прогнозирования стоимости автомобиля."
)

tab1, tab2, tab3 = st.tabs([
    "Анализ данных",
    "Прогноз стоимости",
    "Коэффициенты модели"
])

# Вкладка 1. EDA

with tab1:
    st.header("Исследовательский анализ данных")

    st.write("Загрузите CSV-файл с исходными данными для построения графиков.")

    uploaded_eda = st.file_uploader(
        "CSV-файл для EDA",
        type=["csv"],
        key="eda"
    )

    if st.button("Загрузить тестовый файл cars_test.csv", key="load_test_eda"):
        if TEST_DATA_PATH.is_file():
            st.session_state["eda_df"] = load_test_data()
        else:
            st.error(
                f"Файл не найден: {TEST_DATA_PATH.name}. "
                "Положите cars_test.csv в папку с app.py."
            )

    if uploaded_eda is not None:
        st.session_state["eda_df"] = pd.read_csv(uploaded_eda)

    df = st.session_state.get("eda_df")

    if df is not None:
        st.subheader("Первые строки данных")
        st.dataframe(df.head())

        st.subheader("Основная информация")
        st.write(df.describe(include="all"))

        if "selling_price" in df.columns:
            st.subheader("Распределение стоимости автомобилей")
            _, chart_col, _ = st.columns([3, 14, 3])
            with chart_col:
                fig, ax = plt.subplots(figsize=(8, 4))
                ax.hist(df["selling_price"].dropna(), bins=30)
                ax.set_xlabel("Стоимость")
                ax.set_ylabel("Количество автомобилей")
                st.pyplot(fig)

        for column in ["year", "km_driven", "max_power"]:
            if column in df.columns:
                st.subheader(f"Распределение признака: {column}")
                _, chart_col, _ = st.columns([3, 14, 3])
                with chart_col:
                    fig, ax = plt.subplots(figsize=(8, 4))
                    ax.hist(
                        pd.to_numeric(df[column], errors="coerce").dropna(),
                        bins=30,
                    )
                    ax.set_xlabel(column)
                    ax.set_ylabel("Количество")
                    st.pyplot(fig)

        st.write("Размер датасета:", df.shape)

    else:
        st.info(
            "Загрузите свой CSV или нажмите кнопку для тестового файла."
        )

# Подготовка данных

def prepare_data(data):
    data = data.copy()

    # Проверяем наличие необходимых признаков
    required_features = real_features + cat_features
    missing = [col for col in required_features if col not in data.columns]

    if missing:
        raise ValueError(f"В CSV отсутствуют признаки: {missing}")

    real_part = data[real_features].copy()
    cat_part = encoder.transform(data[cat_features])

    cat_part = pd.DataFrame(
        cat_part,
        columns=ohe_columns,
        index=data.index
    )

    final_data = pd.concat([real_part, cat_part], axis=1)
    final_data = final_data.reindex(
        columns=real_features + ohe_columns
    )

    return scaler.transform(final_data)

# Вкладка 2. Прогноз

with tab2:
    st.header("Прогноз стоимости автомобиля")

    input_mode = st.radio(
        "Выберите способ ввода данных:",
        ["Ввести характеристики", "Загрузить CSV"]
    )

    if input_mode == "Ввести характеристики":

        with st.form("car_form"):
            st.subheader("Числовые характеристики")

            values = {}

            for feature in real_features:
                defaults = {
                    "year": 2018,
                    "km_driven": 50000,
                    "mileage": 20.0,
                    "engine": 1200.0,
                    "max_power": 80.0
                }

                values[feature] = st.number_input(
                    feature,
                    value=float(defaults.get(feature, 0)),
                    min_value=0.0
                )

            st.subheader("Категориальные характеристики")

            for feature in cat_features:
                categories = list(encoder.categories_[
                    cat_features.index(feature)
                ])

                # Исключаем пропущенные значения из списка выбора
                categories = [
                    value for value in categories
                    if not pd.isna(value)
                ]

                if not categories:
                    st.error(f"Нет доступных категорий для {feature}")
                    continue

                values[feature] = st.selectbox(
                    feature,
                    categories
                )

            submitted = st.form_submit_button("Рассчитать стоимость")

        if submitted:
            try:
                new_car = pd.DataFrame([values])
                prepared = prepare_data(new_car)
                prediction = model.predict(prepared)[0]

                st.success(
                    f"Предсказанная стоимость автомобиля: "
                    f"{prediction:,.0f}"
                )
            except Exception as error:
                st.error(f"Ошибка при расчёте: {error}")

    else:
        uploaded_csv = st.file_uploader(
            "Загрузите CSV с характеристиками автомобилей",
            type=["csv"],
            key="prediction"
        )

        if uploaded_csv is not None:
            try:
                new_data = pd.read_csv(uploaded_csv)
                prepared = prepare_data(new_data)
                predictions = model.predict(prepared)

                result = new_data.copy()
                result["predicted_selling_price"] = predictions

                st.subheader("Результаты прогнозирования")
                st.dataframe(result)

                st.download_button(
                    "Скачать результаты CSV",
                    result.to_csv(index=False).encode("utf-8-sig"),
                    file_name="predictions.csv",
                    mime="text/csv"
                )

            except Exception as error:
                st.error(f"Ошибка обработки файла: {error}")

# Вкладка 3. Коэффициенты

with tab3:
    coefficients = pd.Series(
        model.coef_,
        index=real_features + ohe_columns
    )
    coefficients = coefficients.reindex(
        coefficients.abs().sort_values().index
    )

    _, center, _ = st.columns([3, 14, 3])
    with center:
        st.header("Коэффициенты модели Ridge")

        st.write(
            "Коэффициенты показывают направление и величину "
            "влияния признаков на прогноз модели."
        )

        fig, ax = plt.subplots(figsize=(10, 8))
        coefficients.plot(kind="barh", ax=ax)
        ax.set_xlabel("Коэффициент")
        ax.set_ylabel("Признак")
        ax.set_title("Коэффициенты Ridge")
        st.pyplot(fig)

        st.subheader("Таблица коэффициентов")
        st.dataframe(
            coefficients.sort_values(
                key=abs,
                ascending=False
            ).to_frame("Коэффициент")
        )