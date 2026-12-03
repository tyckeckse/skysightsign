# 🌤️ Skysightsign

**Live:** https://skysightsign.vercel.app

En modell tränar på gamla prognoser och lär sig det systematiska felet mellan dessa och historiska utfall. SMHI anger molntäcket i oktas, alltså hur många åttondelar av himlen som är täckta (0–8). Modellen ger därför en sannolikhet för varje okta utifrån prognoserna från sju vädermodeller (se figur) och visar medianen. Eftersom molntäcket ofta är 0 eller 8 oktas (helt klart eller helt mulet) vågar modellen då säga helt klart eller helt mulet, i stället för att gissa på en säker mellansiffra.

![Gamla prognoser och SMHI:s observationer tränar modellen, som sedan rättar dagens prognos](presentation/learning-from-forecasts.svg)

![Sju vädermodeller går in i okta-modellen, som ger en sannolikhet för varje okta. Medianen, här 8 av 8 (100 procent), blir prognosen](presentation/okta-forecast.svg)

## Källor

Väderikoner: Yr/NRK, CC BY 4.0. Prognosdata: Open-Meteo. Observationer: SMHI. Karta: © OpenStreetMap contributors.
