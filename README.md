# GOES-19 Cloud-Top Temperature (Em Testes)

Este projeto baixa automaticamente o arquivo mais recente do satelite **GOES-19** (produto `ABI-L2-CMIPF`, banda `C13`) no dia atual (calendario juliano), salva em `dados/` e processa a regiao definida por coordenadas e raio.

## O que o script faz hoje

- Busca o arquivo mais recente disponivel em `noaa-goes19/ABI-L2-CMIPF/YYYY/DDD/HH/`.
- Baixa o arquivo `.nc` para a pasta `dados/`.
- Converte a temperatura de brilho do topo das nuvens para graus Celsius.
- Filtra apenas a area dentro do raio configurado (`CENTER_LAT`, `CENTER_LON`, `RADIUS_KM`).
- Exibe estatisticas da regiao (`Tmin`, `Tmed`, `Tmax`).
- Mostra uma imagem da regiao com mapa de cores de temperatura.
- Imprime uma mensagem de inferencia de chuva ("chuva provavel" ou "sem sinal forte"), baseada em limiares de topo de nuvem fria.

## Configuracao principal

No arquivo `index.py`, ajuste:

- `CENTER_LAT`
- `CENTER_LON`
- `RADIUS_KM`

## Como executar

1. Instale as dependencias:

```bash
python -m pip install -r requirements.txt
```

2. Execute:

```bash
python index.py
```

## Status do projeto

**Projeto em fase de testes.**

As regras de chuva atuais sao heuristicas baseadas em temperatura do topo das nuvens (IR) e ainda estao sendo calibradas/validadas para uso operacional.
