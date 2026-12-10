"""FreshBox marketing and operations dashboard."""
from pathlib import Path
import pandas as pd
import streamlit as st
from src.prepare_delivery import rank_vouchers

ROOT = Path(__file__).resolve().parent
OUT = ROOT

st.set_page_config(page_title='FreshBox Customer Intelligence', layout='wide')
st.sidebar.title('FreshBox')
page = st.sidebar.radio('Page', ['Overview', 'Customer lookup', 'City forecast'])
try:
    customers = pd.read_csv(OUT / 'outputs/customer_lookup.csv')
    forecast = pd.read_csv(OUT / 'submissions/orders_forecast.csv', parse_dates=['date'])
    personas = pd.read_csv(ROOT / 'outputs/segmentation/persona_summary.csv')
except FileNotFoundError:
    st.error('Run python run_all.py to rebuild the project outputs.')
    st.stop()

st.sidebar.subheader('Voucher assumptions')
budget = st.sidebar.number_input('Budget (INR)', min_value=0, value=200000, step=10000)
cost = st.sidebar.number_input('Voucher cost (INR)', min_value=1, value=200, step=50)
effectiveness = st.sidebar.slider('Save rate (%)', 0, 100, 30) / 100
months = st.sidebar.slider('Extra retained months', 1, 12, 6)
margin = st.sidebar.slider('Profit margin (%)', 0, 100, 25) / 100
selected = rank_vouchers(customers, budget, cost, effectiveness, months, margin)
selected_ids = set(selected.customer_id)

if page == 'Overview':
    st.title('FreshBox Customer Intelligence')
    st.caption('March customer risk and retention; June 1–28 city demand.')
    a, b, c, d = st.columns(4)
    a.metric('Active customers', f'{len(customers):,}')
    b.metric('At risk (15%+)', f'{(customers.churn_probability >= .15).sum():,}')
    c.metric('Voucher recipients', f'{len(selected):,}')
    d.metric('Expected net value', f'INR {selected.expected_net.sum():,.0f}')
    st.caption('Expected value is simulated under the selected assumptions, not realized profit.')
    st.bar_chart(personas.set_index('persona')['customers'])
    st.dataframe(personas[['persona','customers','feb_churn_pct','marketing_action']], hide_index=True)
    st.download_button('Download scenario voucher list', selected[['customer_id']].to_csv(index=False), 'voucher_list.csv', 'text/csv')

elif page == 'Customer lookup':
    st.title('Customer lookup')
    st.caption('Enter a March 2026 active customer ID. Historical inactive customers have no March risk score.')
    entered = st.text_input('Customer ID', placeholder='FB116714').strip().upper()
    if not entered:
        st.info('Enter an ID to view the customer profile.')
    else:
        matches = customers[customers.customer_id == entered]
        if matches.empty:
            st.warning('ID not found in the March active population.')
        else:
            customer = matches.iloc[0]
            p = float(customer.churn_probability)
            risk = 'High priority' if p >= .20 else ('At risk' if p >= .15 else 'Low risk')
            ev = p * customer.estimated_spend * effectiveness * months * margin - cost
            a, b, c = st.columns(3)
            a.metric('Churn probability', f'{p:.1%}')
            b.metric('Risk tier', risk)
            c.metric('Voucher decision', 'Send' if entered in selected_ids else 'Do not send')
            st.subheader(customer.persona)
            st.write('Suggested action: ' + customer.marketing_action)
            profile = personas[personas.persona == customer.persona].iloc[0]
            st.write(f"Persona historical churn: {profile.feb_churn_pct:.2f}% (February to March).")
            st.write(f"Persona average spend: INR {profile.avg_spend:,.0f}; average sessions: {profile.avg_sessions:.1f}; average skipped weeks: {profile.avg_skipped:.1f}.")
            st.subheader('Risk evidence')
            st.write(f"Orders/week: {customer.orders_per_week:.2f}; skip rate: {customer.skip_rate:.0%}; last known rating: {customer.last_known_rating if pd.notna(customer.last_known_rating) else 'Not observed'}; service-friction count: {customer.total_friction:.0f}.")
            st.write('Top positive Logistic Regression contributions: ' + customer.lr_risk_factors)
            st.caption('These are local contributions to the Logistic Regression component, not exact explanations of the blended probability or causal effects.')
            st.subheader('Voucher reasoning')
            st.write(f'Estimated normalized monthly spend: INR {customer.estimated_spend:,.0f}. Expected net value: INR {ev:,.2f}.')
            if entered in selected_ids:
                st.success('Positive expected value and inside the current budget ranking.')
            elif ev <= 0:
                st.info('Expected benefit does not exceed voucher cost.')
            else:
                st.info('Positive expected value, but outside the current budget ranking.')

else:
    
    st.title('City order forecast')
    st.caption('Forecast period: 1–28 June 2026')

    # Available cities
    cities = sorted(forecast['city'].unique())

    # Select forecast view
    mode = st.selectbox(
        'Forecast view',
        ['All cities', 'Compare cities'] + cities
    )

    # Filter the forecast data
    if mode == 'All cities':
        view = forecast.copy()

    elif mode == 'Compare cities':
        chosen = st.multiselect(
            'Select cities',
            cities,
            default=['Ahmedabad', 'Mumbai']
        )

        if not chosen:
            st.info('Please select at least one city.')
            st.stop()

        view = forecast[forecast['city'].isin(chosen)]

    else:
        view = forecast[forecast['city'] == mode]

    # Calculate total orders for each day
    daily = view.groupby('date')['predicted_orders'].sum()

    # Summary metrics
    a, b, c = st.columns(3)

    a.metric('28-day predicted orders', f'{daily.sum():,.0f}')
    b.metric('Daily average', f'{daily.mean():,.1f}')
    c.metric('Cities selected', view['city'].nunique())

    # Daily forecast for each selected city
    st.subheader('Daily order forecast by city')

    comparison = view.pivot(
        index='date',
        columns='city',
        values='predicted_orders'
    )

    st.line_chart(comparison, height=450)

    st.caption('Each line represents one city.')

    # Individual city comparison
    if view['city'].nunique() > 1:

        st.subheader('Daily forecast by city')

        comparison = view.pivot(
            index='date',
            columns='city',
            values='predicted_orders'
        )

        st.line_chart(comparison)

        st.caption('Compare daily demand across selected cities.')

    # Forecast data table
    st.subheader('Forecast data')

    view = view.sort_values(['date', 'city'])

    st.dataframe(view, hide_index=True)

    # Historical forecast errors
    validation_file = ROOT / 'reports/city_forecast_validation.csv'

    if validation_file.exists():

        validation = pd.read_csv(validation_file)

        validation = validation[
            validation['city'].isin(view['city'])
        ]

        st.subheader('Historical forecast errors')
        st.dataframe(validation, hide_index=True)

        st.caption(
            'These errors are from four historical folds, '
            'not the hidden June outcomes.'
        )

    # Download selected forecast
    download = view.copy()
    download['date'] = download['date'].dt.strftime('%Y-%m-%d')

    st.download_button(
        'Download selected forecast',
        download.to_csv(index=False),
        'selected_forecast.csv',
        'text/csv'
    )

    # Download complete forecast
    st.download_button(
        'Download all city forecasts',
        forecast.assign(
            date=forecast['date'].dt.strftime('%Y-%m-%d')
        ).to_csv(index=False),
        'orders_forecast.csv',
        'text/csv'
    )

    st.caption(
        'Unknown promotions and holidays are assumed inactive. '
        'Actual hidden outcomes are unavailable.'
    )