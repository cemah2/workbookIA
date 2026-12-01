"""The reference queries of chapter B10 (one source for the solutions notebook and tests/test_chb10_queries.py).

Each key is the variable of the exercise notebook (``Q8A`` for B10.8 a); the value is the SQL text. The buggy
queries of 🐛 B10.12 are in ``BUGGY``: the exercise notebook gives them, the learner fixes them.
"""

REFERENCE = {
    # --- B10.8: SELECT, WHERE, ORDER BY, LIMIT, GROUP BY, HAVING (Penguins, California)
    "Q8A": """
SELECT penguin_id, species, sex, body_mass_g
FROM penguins
WHERE island = 'Biscoe' AND body_mass_g >= 5500
ORDER BY body_mass_g DESC, penguin_id
""",
    "Q8B": """
SELECT species, COUNT(*) AS n, AVG(body_mass_g) AS mean_mass
FROM penguins
GROUP BY species
ORDER BY species
""",
    "Q8C": """
SELECT species, island, COUNT(*) AS n
FROM penguins
GROUP BY species, island
HAVING COUNT(*) >= 50
ORDER BY n DESC, species
""",
    "Q8D": """
SELECT CAST(MedInc AS INTEGER) AS income_band, COUNT(*) AS n, AVG(MedHouseVal) AS mean_value
FROM california
GROUP BY income_band
HAVING COUNT(*) >= 30
ORDER BY income_band
""",
    # --- B10.11: joins, anti-join, CTE (the shop)
    "Q11A": """
SELECT COALESCE(p.category, 'sans catégorie') AS category,
       SUM(o.quantity * o.unit_price) AS revenue
FROM orders AS o
JOIN products AS p ON p.product_id = o.product_id
WHERE o.status = 'paid'
GROUP BY COALESCE(p.category, 'sans catégorie')
ORDER BY revenue DESC
""",
    "Q11B": """
SELECT c.customer_id, c.signup_date
FROM customers AS c
LEFT JOIN orders AS o ON o.customer_id = c.customer_id
WHERE o.order_id IS NULL
ORDER BY c.customer_id
""",
    "Q11C": """
SELECT c.channel,
       COUNT(DISTINCT c.customer_id) AS n_customers,
       COUNT(DISTINCT o.customer_id) AS n_buyers
FROM customers AS c
LEFT JOIN orders AS o ON o.customer_id = c.customer_id AND o.status = 'paid'
GROUP BY c.channel
ORDER BY c.channel
""",
    "Q11D": """
WITH basket AS (
    SELECT o.customer_id, COALESCE(c.country, 'inconnu') AS country,
           AVG(o.quantity * o.unit_price) AS avg_basket
    FROM orders AS o
    JOIN customers AS c ON c.customer_id = o.customer_id
    WHERE o.status = 'paid'
    GROUP BY o.customer_id
), by_country AS (
    SELECT country, AVG(avg_basket) AS country_avg
    FROM basket
    GROUP BY country
)
SELECT b.customer_id, b.country, b.avg_basket, k.country_avg
FROM basket AS b
JOIN by_country AS k ON k.country = b.country
WHERE b.avg_basket > 2 * k.country_avg
ORDER BY b.customer_id
""",
    # --- B10.12: the three queries, fixed
    "Q12A": """
SELECT c.customer_id, COUNT(o.order_id) AS n_paid
FROM customers AS c
LEFT JOIN orders AS o ON o.customer_id = c.customer_id AND o.status = 'paid'
GROUP BY c.customer_id
ORDER BY c.customer_id
""",
    "Q12B": """
WITH o AS (SELECT customer_id, COUNT(*) AS n_orders FROM orders GROUP BY customer_id),
     t AS (SELECT customer_id, COUNT(*) AS n_tickets FROM events WHERE event_type = 'ticket' GROUP BY customer_id)
SELECT o.customer_id, o.n_orders, t.n_tickets
FROM o JOIN t ON t.customer_id = o.customer_id
ORDER BY o.customer_id
""",
    "Q12C": """
SELECT p.category, AVG(o.quantity) AS mean_quantity
FROM orders AS o
JOIN products AS p ON p.product_id = o.product_id
WHERE p.category IS NOT NULL
GROUP BY p.category
ORDER BY p.category
""",
    # --- B10.13: windows
    "Q13A": """
WITH ranked AS (
    SELECT customer_id, event_at, event_type,
           ROW_NUMBER() OVER (PARTITION BY customer_id ORDER BY event_at DESC, event_id DESC) AS rn
    FROM events
)
SELECT customer_id, event_at, event_type
FROM ranked
WHERE rn = 1
ORDER BY customer_id
""",
    "Q13B": """
SELECT customer_id, order_id, ordered_at,
       julianday(ordered_at)
         - julianday(LAG(ordered_at) OVER (PARTITION BY customer_id ORDER BY ordered_at, order_id)) AS gap_days
FROM orders
WHERE status = 'paid'
ORDER BY customer_id, ordered_at, order_id
""",
    "Q13C": """
WITH daily AS (
    SELECT date(ordered_at) AS day, SUM(quantity * unit_price) AS revenue
    FROM orders
    WHERE status = 'paid'
    GROUP BY date(ordered_at)
)
SELECT day, revenue,
       AVG(revenue) OVER (ORDER BY day ROWS BETWEEN 6 PRECEDING AND CURRENT ROW) AS revenue_7
FROM daily
ORDER BY day
""",
    # --- B10.14: the same question in SQL and in pandas
    "Q14": """
SELECT COALESCE(c.country, 'inconnu') AS country,
       strftime('%Y', o.ordered_at) AS year,
       SUM(o.quantity * o.unit_price) AS revenue
FROM orders AS o
JOIN customers AS c ON c.customer_id = o.customer_id
WHERE o.status = 'paid'
GROUP BY 1, 2
ORDER BY country, year
""",
    # --- B10.19: the interview classics
    "Q19A": """
SELECT customer_id, product_id, ordered_at, COUNT(*) AS n
FROM orders
GROUP BY customer_id, product_id, ordered_at
HAVING COUNT(*) > 1
ORDER BY customer_id, ordered_at, product_id
""",
    "Q19B": """
WITH clean AS (
    SELECT DISTINCT customer_id, product_id, ordered_at, quantity, unit_price, status, coupon
    FROM orders
    WHERE status = 'paid'
), per_product AS (
    SELECT p.category, p.name, p.product_id, SUM(c.quantity * c.unit_price) AS revenue
    FROM clean AS c
    JOIN products AS p ON p.product_id = c.product_id
    WHERE p.category IS NOT NULL
    GROUP BY p.product_id
), ranked AS (
    SELECT category, name, revenue,
           ROW_NUMBER() OVER (PARTITION BY category ORDER BY revenue DESC, product_id) AS rank
    FROM per_product
)
SELECT category, name, revenue, rank
FROM ranked
WHERE rank <= 2
ORDER BY category, rank
""",
    "Q19C": """
WITH cohort AS (
    SELECT customer_id, strftime('%Y-%m', signup_date) AS cohort,
           CAST(strftime('%Y', signup_date) AS INTEGER) * 12 + CAST(strftime('%m', signup_date) AS INTEGER) AS m0
    FROM customers
), activity AS (
    SELECT DISTINCT o.customer_id,
           CAST(strftime('%Y', o.ordered_at) AS INTEGER) * 12 + CAST(strftime('%m', o.ordered_at) AS INTEGER) AS m
    FROM orders AS o
    WHERE o.status = 'paid'
), sizes AS (
    SELECT cohort, COUNT(*) AS n_customers FROM cohort GROUP BY cohort
)
SELECT c.cohort, a.m - c.m0 AS month_offset,
       1.0 * COUNT(DISTINCT a.customer_id) / s.n_customers AS retention
FROM cohort AS c
JOIN activity AS a ON a.customer_id = c.customer_id
JOIN sizes AS s ON s.cohort = c.cohort
WHERE a.m - c.m0 BETWEEN 0 AND 5 AND c.cohort <= '2025-12'
GROUP BY c.cohort, month_offset
ORDER BY c.cohort, month_offset
""",
}

# 🐛 B10.12: what the colleague wrote (the exercise notebook gives these; one mistake in each)
BUGGY = {
    "Q12A": """
SELECT c.customer_id, COUNT(o.order_id) AS n_paid
FROM customers AS c
LEFT JOIN orders AS o ON o.customer_id = c.customer_id
WHERE o.status = 'paid'
GROUP BY c.customer_id
ORDER BY c.customer_id
""",
    "Q12B": """
SELECT o.customer_id, COUNT(*) AS n_orders, COUNT(*) AS n_tickets
FROM orders AS o
JOIN events AS e ON e.customer_id = o.customer_id AND e.event_type = 'ticket'
GROUP BY o.customer_id
ORDER BY o.customer_id
""",
    "Q12C": """
SELECT p.category, SUM(o.quantity) / COUNT(*) AS mean_quantity
FROM orders AS o
JOIN products AS p ON p.product_id = o.product_id
WHERE p.category IS NOT NULL
GROUP BY p.category
ORDER BY p.category
""",
}
