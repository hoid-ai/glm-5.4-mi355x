FROM lmsysorg/sglang-rocm:glm-5.4@sha256:bb46c284a6ae7d749b6e0e8df9220bd259dc9e4ad336e87d9114cc2d82ded40e
COPY . /opt/glm54-engine
RUN /opt/glm54-engine/build.sh
EXPOSE 30000 8000
ENTRYPOINT ["/opt/glm54-engine/run.sh"]
