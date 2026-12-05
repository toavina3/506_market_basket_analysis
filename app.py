import ast
import pandas as pd
import streamlit as st
from mlxtend.preprocessing import TransactionEncoder
from mlxtend.frequent_patterns import apriori, association_rules

st.set_page_config(page_title="Market Basket Analysis", layout="wide")
st.title("Market Basket Analysis")

@st.cache_data
def load_rules():
    df2 = pd.read_csv("cleaned_transactions.csv")
    transactions = df2["items"].apply(ast.literal_eval).tolist()
    te = TransactionEncoder()
    basket = pd.DataFrame(te.fit(transactions).transform(transactions), columns=te.columns_)
    itemsets = apriori(basket, min_support=50 / len(df2), use_colnames=True)
    rules = association_rules(itemsets, metric="confidence", min_threshold=0.3)
    antecedents = sorted(set().union(*rules["antecedents"])) if not rules.empty else []
    consequents = sorted(set().union(*rules["consequents"])) if not rules.empty else []
    return rules, antecedents, consequents, len(df2)

rules, antecedent_items, consequent_items, n = load_rules()
st.write(f"**Transactions:** {n:,} | **Association rules:** {len(rules):,}")

col1, col2 = st.columns(2)
with col1:
    selected_a = st.multiselect("Choose antecedent item(s)", antecedent_items)
with col2:
    selected_c = st.multiselect("Choose consequent item(s)", consequent_items)

result = rules.copy()
if selected_a:
    result = result[result["antecedents"] == frozenset(selected_a)]
if selected_c:
    result = result[result["consequents"] == frozenset(selected_c)]

if selected_a or selected_c:
    if result.empty:
        st.info("No rules match this selection.")
    else:
        result = result.assign(
            Antecedent=result["antecedents"].apply(lambda x: ", ".join(sorted(x))),
            Consequent=result["consequents"].apply(lambda x: ", ".join(sorted(x)))
        )[["Antecedent", "Consequent", "support", "confidence", "lift"]]
        result = result.sort_values("lift", ascending=False)
        result[["support", "confidence"]] *= 100
        result = result.rename(columns={"support": "Support (%)", "confidence": "Confidence (%)"})
        st.dataframe(result, use_container_width=True, hide_index=True)
else:
    st.info("Select antecedent item(s) to find consequents, or consequent item(s) to find antecedents.")
