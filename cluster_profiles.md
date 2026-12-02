# Cluster profiles

AI-assisted reference. Segment names are labels applied to measured profiles. They are not columns in the source file.

Customers: 8950. Empty neurons: 0 of 100.
Shares use customers. Means are in original feature units. No row was deleted for being an IQR outlier.

## Segment 0: High-purchase payers

1307 customers (14.6%). Training rows 1034. Held-out rows 273.
High relative to the portfolio (|z| >= 0.5): ONEOFF_PURCHASES_FREQUENCY, PURCHASES_TRX, PURCHASES.
Low relative to the portfolio (|z| >= 0.5): none.
Balance 2130.38, purchases 3992.80, cash advance 510.92, credit limit 7325.06, payments 3909.67, full-payment rate 0.303, purchase frequency 0.933.
Purchase volume is high and the full-payment rate is above the portfolio average. A rewards offer is more consistent with this profile than a balance-transfer offer.

## Segment 1: Cash-advance users

2680 customers (29.9%). Training rows 2148. Held-out rows 532.
High relative to the portfolio (|z| >= 0.5): CASH_ADVANCE_FREQUENCY, CASH_ADVANCE_TRX, BALANCE.
Low relative to the portfolio (|z| >= 0.5): PURCHASES_FREQUENCY, PURCHASES_INSTALLMENTS_FREQUENCY.
Balance 3101.84, purchases 273.56, cash advance 2499.95, credit limit 4938.89, payments 2041.30, full-payment rate 0.022, purchase frequency 0.173.
Cash-advance activity is high relative to the portfolio and purchase volume is below the portfolio average. A cash-advance fee review and a repayment plan fit this profile better than a purchase reward.

## Segment 2: Moderate-activity majority

4963 customers (55.5%). Training rows 3978. Held-out rows 985.
High relative to the portfolio (|z| >= 0.5): none.
Low relative to the portfolio (|z| >= 0.5): none.
Balance 585.27, purchases 609.90, cash advance 280.73, credit limit 3508.82, payments 993.56, full-payment rate 0.185, purchase frequency 0.545.
This segment is not high on the strongest spending or borrowing features. A small reactivation offer is more consistent than a credit-limit increase.

## At-risk review list

The table has no churn label. Segment 1 is the payment-stress review list because its measured cash advance, balance, and full-payment rate separate it from the other two segments. That is a screening rule, not a churn probability.

## Cross-sell suggestion

Segment 0 already has the high purchase mean, so a rewards offer is aimed at spend that is already there. Segment 2 is the majority and is not extreme on the z-score screen. Its installment purchases sit above its one-off purchases in the saved means, so an installment-linked offer is the suggestion that matches that mix. It has not been tested.

Full means and standard deviations are in outputs/segment_feature_stats.csv.
