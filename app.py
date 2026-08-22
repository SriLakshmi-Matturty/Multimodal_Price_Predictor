import streamlit as st
import pandas as pd

from inference_pipeline import predict_price

# PAGE CONFIGURATION
st.set_page_config(
    page_title="Multimodal Product Price Predictor",
    page_icon="",
    layout="wide"
)

# HEADER
st.title("Multimodal Product Price Predictor")

st.markdown(
    """
    ### AI-Based Product Price Prediction

    This application predicts product prices using a multimodal
    machine learning pipeline combining:

    - **Text embeddings** using BGE-M3
    - **Image embeddings** using DINOv2
    - **Structured product features**
    - **FAISS similarity retrieval**
    - **Learned gated multimodal fusion**
    """
)

st.divider()

# INPUT SECTION
st.subheader("Product Information")

catalog_content = st.text_area(
    "Product Description",
    placeholder=(
        "Enter the product title and description..."
    ),
    height=180
)

image_url = st.text_input(
    "Product Image URL",
    placeholder=(
        "https://example.com/product-image.jpg"
    )
)

# PREDICTION BUTTON
predict_button = st.button(
    "Predict Price",
    type="primary",
    use_container_width=True
)

# RUN INFERENCE
if predict_button:

    # Input validation
    if not catalog_content.strip():
        st.error(
            "Please enter a product description."
        )
        st.stop()

    if not image_url.strip():
        st.error(
            "Please enter a product image URL."
        )
        st.stop()

    # Run complete inference pipeline
    with st.spinner(
        "Running multimodal inference..."
    ):
        try:
            result = predict_price(
                catalog_content=catalog_content,
                image_url=image_url
            )
        except Exception as e:
            st.error(
                "Prediction failed."
            )
            st.exception(e)
            st.stop()

    # PREDICTED PRICE
    predicted_price = result[
        "predicted_price"
    ]

    st.success(
        "Prediction completed successfully!"
    )

    st.image(
        image_url.strip(),
        caption="Input Product Image",
        use_container_width=True
    )

    st.subheader(
        "Predicted Price"
    )

    price_col1, price_col2, price_col3 = st.columns(
        [1, 2, 1]
    )

    with price_col2:
        st.metric(
            label="Estimated Product Price",
            value=f"${predicted_price:,.2f}"
        )

    # GATED MULTIMODAL CONTRIBUTION
    st.divider()
    st.subheader(
        "Learned Multimodal Contribution"
    )
    text_gate = result[
        "text_gate"
    ]
    image_gate = result[
        "image_gate"
    ]
    structured_gate = result[
        "structured_gate"
    ]

    # Gate metrics
    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            label="Text",
            value=f"{text_gate * 100:.1f}%"
        )

    with col2:
        st.metric(
            label="Image",
            value=f"{image_gate * 100:.1f}%"
        )

    with col3:
        st.metric(
            label="Structured",
            value=f"{structured_gate * 100:.1f}%"
        )

    # Gate chart
    gate_df = pd.DataFrame(
        {
            "Modality": [
                "Text",
                "Image",
                "Structured"
            ],
            "Contribution": [
                text_gate,
                image_gate,
                structured_gate
            ]
        }
    )

    st.bar_chart(
        gate_df.set_index("Modality")
    )

    # FAISS NEIGHBORS
    st.divider()

    st.subheader(
        "Similar Products Retrieved by FAISS"
    )

    neighbor_ids = result[
        "neighbor_sample_ids"
    ]

    neighbor_prices = result[
        "neighbor_prices"
    ]

    neighbor_similarities = result[
        "neighbor_similarities"
    ]

    neighbor_rows = []

    for sample_id, price, similarity in zip(
        neighbor_ids,
        neighbor_prices,
        neighbor_similarities
    ):
        neighbor_rows.append(
            {
                "Sample ID": int(
                    sample_id
                ),

                "Price": float(
                    price
                ),

                "Similarity": float(
                    similarity
                )
            }
        )

    neighbors_df = pd.DataFrame(
        neighbor_rows
    )

    st.dataframe(
        neighbors_df,
        use_container_width=True,
        hide_index=True
    )

    # RETRIEVAL SUMMARY
    st.subheader(
        "Retrieval Summary"
    )

    if len(neighbor_prices) > 0:
        retrieval_col1, retrieval_col2, retrieval_col3 = (
            st.columns(3)
        )
        with retrieval_col1:
            st.metric(
                "Nearest Neighbor Price",
                f"${neighbor_prices[0]:,.2f}"
            )

        with retrieval_col2:
            st.metric(
                "Median Neighbor Price",
                f"${float(pd.Series(neighbor_prices).median()):,.2f}"
            )

        with retrieval_col3:
            st.metric(
                "Highest Similarity",
                f"{max(neighbor_similarities):.4f}"
            )

# FOOTER
st.divider()

st.caption(
    "BGE-M3 + DINOv2 + Structured Features + "
    "FAISS + Learned Gated Multimodal Fusion"
)
