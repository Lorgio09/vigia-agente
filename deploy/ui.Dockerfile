# Interfaz minima: una pagina HTML servida por nginx, que tambien redirige
# /api/ a la API. Construir (desde la raiz del repo):
#   docker build -f deploy/ui.Dockerfile -t vigia-ui:v1 .
FROM nginx:1.27-alpine

# La imagen de nginx convierte /etc/nginx/templates/*.template en
# /etc/nginx/conf.d/*.conf reemplazando ${API_URL} al arrancar.
ENV API_URL=http://vigia-api:8000
COPY deploy/ui/nginx.conf.template /etc/nginx/templates/default.conf.template
COPY deploy/ui/index.html /usr/share/nginx/html/index.html
EXPOSE 80
