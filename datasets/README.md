# Comparison data

[Text](text.zip) contains six UTF-8 CSV files with 2,472 rows and 931 source IDs. Read with `utf-8-sig`. Use `Low_Requirements.strip()` as input, `Instruction` as the target and `text:{CSV stem}:{id}` as the row key. Preserve the original `source_id` when preparing lineage. The splitter adds the corpus namespace.

[Split assignments](splits.csv) identify every row, its source, connected group and partition. General pools the three domains within each partition. No group crosses partitions.

| Domain | Train | Validation | Test |
| --- | ---: | ---: | ---: |
| Text | 1,978 | 247 | 247 |
| Image | 800 | 100 | 100 |
| FlowChart | 1,200 | 150 | 150 |
| General | 3,978 | 497 | 497 |

## Visual inputs

The structured path serializes a visual model's description as JSON for the domain prompt. The direct visual baseline receives the original image. Examples below illustrate the schema only.

```json
{"description":"A cup on a table.","details":{"objects":["cup","table"],"scene":"kitchen","spatial_info":{"cup":"on the table"}}}
```

## FlowChart

The [current images](flowcharts/) are PlantUML activity diagrams. Extract the ten ZIP files into `data/raw/flowchart/diagrams/`. Each archive contains one topic with 75 simple, 60 medium and 15 complex diagrams. The [manifest](flowcharts/manifest.csv) links PNGs to [PlantUML sources](activity-diagrams.zip), SHA-256 hashes and split assignments (1,200 train, 150 validation, 150 test).

Each PNG and its PlantUML source share the same filename stem. Prefix the stem with `flowchart:` to obtain its row ID. The conversion uses the actors, use cases and relationships from that row. Swimlane order is a presentation choice. It does not establish execution order in the original use-case diagram. Historical scores apply to the earlier inputs.

To render the published diagrams, extract the source archive and run the following command from its root with PlantUML 1.2024.3 and Java 17.

```bash
java -jar /path/to/plantuml.jar -charset UTF-8 -tpng -Sdpi=140 "*/*.puml"
```

The earlier synthetic template generator produces a different dataset. Dataset terms remain those of their respective sources.
