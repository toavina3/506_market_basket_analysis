import ast
import pandas as pd
import streamlit as st
from mlxtend.preprocessing import TransactionEncoder
from mlxtend.frequent_patterns import apriori, association_rules

st.set_page_config(page_title="Market Basket Analysis", layout="wide")
st.title("Market Basket Analysis")
st.caption("Explore associations between menu items")

@st.cache_data
def load_rules():
    df2 = pd.read_csv("cleaned_transactions.csv")
    df2["items"] = df2["items"].apply(ast.literal_eval)

    transactions = df2["items"].tolist()
    te = TransactionEncoder()
    basket = pd.DataFrame(te.fit(transactions).transform(transactions),
                          columns=te.columns_)

    itemsets = apriori(basket, min_support=50 / len(df2), use_colnames=True)
    rules = association_rules(itemsets, metric="confidence", min_threshold=0.3)
    return rules, sorted(te.columns_), len(df2)

rules, items, n = load_rules()
st.write(f"**Valid transactions:** {n:,}  |  **Association rules:** {len(rules):,}")

selected = st.multiselect("Select antecedent item(s)", items)

if selected:
    result = rules[rules["antecedents"] == frozenset(selected)].copy()
    if result.empty:
        st.info("No association rules found for this antecedent combination.")
    else:
        result["Antecedent"] = result["antecedents"].apply(lambda x: ", ".join(sorted(x)))
        result["Consequent"] = result["consequents"].apply(lambda x: ", ".join(sorted(x)))
        result = result[["Antecedent", "Consequent", "support", "confidence", "lift"]]
        result = result.sort_values("lift", ascending=False)
        result[["support", "confidence"]] *= 100
        result = result.rename(columns={
            "support": "Support (%)",
            "confidence": "Confidence (%)",
            "lift": "Lift"
        })
        st.dataframe(result, use_container_width=True, hide_index=True)
else:
    st.info("Select one or more items above to see their associated consequents.")
