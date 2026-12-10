import streamlit as st, requests, os
st.set_page_config(page_title="Shipment Delay Early Warning",page_icon="🚚")
st.title("🚚 Shipment Late-Delivery Early Warning")
st.caption("Demo interface for a fictional cold-chain distributor.")
api=os.getenv("API_URL","http://localhost:8000")
with st.form("shipment"):
    c1,c2=st.columns(2)
    distance=c1.number_input("Distance (km)",min_value=0.0,value=120.0)
    weight=c2.number_input("Package weight (kg)",min_value=0.0,value=8.0)
    hours=c1.number_input("Scheduled delivery hours",min_value=.1,value=5.0)
    ts=c2.text_input("Event timestamp (ISO 8601)",value="2024-12-01T10:00:00+05:30")
    origin=c1.text_input("Origin hub",value="HUB_01")
    dest=c2.text_input("Destination hub",value="HUB_05")
    route=c1.text_input("Route ID",value="R001")
    warehouse=c2.text_input("Warehouse ID",value="WH_01")
    vehicle=c1.selectbox("Vehicle",["van","truck","refrigerated_truck","bike"])
    region=c2.selectbox("Region",["North","South","East","West","Central"])
    traffic=c1.selectbox("Traffic",["low","medium","high"])
    weather=c2.selectbox("Weather",["clear","rain","fog","storm"])
    submitted=st.form_submit_button("Predict delivery risk")
if submitted:
    payload={"distance_km":distance,"package_weight_kg":weight,"scheduled_delivery_hours":hours,
    "event_timestamp":ts,"origin_hub":origin,"destination_hub":dest,"route_id":route,
    "vehicle_type":vehicle,"warehouse_id":warehouse,"region":region,"traffic_level":traffic,"weather":weather}
    try:
        response=requests.post(api+"/predict",json=payload,timeout=2)
        response.raise_for_status()
        result=response.json()
        st.metric("Late-delivery probability",f"{result['late_probability']:.1%}")
        st.subheader("Prediction: "+result["prediction"].replace("_"," ").title())
    except Exception as e: st.error(f"API request failed: {e}. Start the API and train the model first.")
