from neo4j import GraphDatabase

class Neo4jConnector:
    def __init__(self, uri, user, password):
        self.driver = GraphDatabase.driver(uri, auth=(user, password))

    def close(self):
        self.driver.close()

    def add_entity(self, entity_name, entity_type, traits):
        """Create or merge an entity node in Neo4j."""
        if entity_type == "person" and len(traits) > 0:
            query = """
            MERGE (e:{entity_type} {{name: $name}})
            SET e.personality_traits = $traits
            """.format(entity_type=entity_type)
        else:
            query = """
            MERGE (e:{entity_type} {{name: $name}})
            """.format(entity_type=entity_type)

        with self.driver.session() as session:
            session.run(query, name=entity_name, traits=traits)

    def add_relation(self, source_name, target_name, relation):
        """Create or merge a relationship between two nodes."""
        query = """
        MATCH (a {{name: $source_name}}), (b {{name: $target_name}})
        MERGE (a)-[r:{relation}]->(b)
        """.format(relation=relation.upper())
        with self.driver.session() as session:
            session.run(query, source_name=source_name, target_name=target_name)
