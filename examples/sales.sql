SELECT c.region, p.product_name, SUM(o.quantity) AS total_quantity,
       SUM(o.quantity * p.price) AS total_sales
FROM orders AS o
JOIN customers AS c ON o.customer_id = c.customer_id
JOIN products AS p ON o.product_id = p.product_id
GROUP BY c.region, p.product_name
ORDER BY total_sales DESC
