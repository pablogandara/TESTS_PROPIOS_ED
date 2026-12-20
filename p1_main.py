# -*- coding: utf-8 -*-
"""
p1_main.py : ** OPTIONAL ** Si heu fet un main vostre, poseu aquí el codi.
                            Aquest arxiu no s'avalua automàticament.

Aquí podeu posar el vostre codi de proves per testejar les funcionalitats
implementades.

Exemples d'ús:
    - Carregar la col·lecció d'imatges
    - Generar UUID per a totes les imatges
    - Llegir metadades d'algunes imatges
    - Visualitzar imatges
    - Carregar i mostrar galeries
    - Fer cerques i crear galeries a partir dels resultats
"""

import os
import cfg
from ImageFiles import ImageFiles
from ImageID import ImageID
from ImageData import ImageData
from ImageViewer import ImageViewer
from Gallery import Gallery
from SearchMetadata import SearchMetadata


def sync_collection(image_files, image_id, image_data):
    """Func1-3: llegeix el disc i actualitza UUIDs i metadades."""
    image_files.reload_fs(cfg.get_root())

    for file in image_files.files_removed():
        uuid = image_id.get_uuid(file)
        if uuid is not None:
            image_data.remove_image(uuid)
            image_id.remove_uuid(uuid)

    for file in image_files.files_added():
        uuid = image_id.generate_uuid(file)
        if uuid is not None:
            image_data.add_image(uuid, file)
            try:
                image_data.load_metadata(uuid)
            except FileNotFoundError:
                pass

    print("Col·lecció: {} imatges (+{} / -{})\n".format(
        len(image_data), len(image_files.files_added()), len(image_files.files_removed())))


def gallery_from_search(name, uuids, image_id, image_data, viewer):
    """Func7: crea una galeria a partir del resultat d'una cerca."""
    gallery = Gallery(image_id, viewer)
    gallery.name = name
    for uuid in uuids:
        gallery.add_image_at_end(uuid)
    return gallery


def main():
    image_files = ImageFiles()
    image_id = ImageID()
    image_data = ImageData()
    viewer = ImageViewer(image_data)
    search = SearchMetadata(image_data)
    galleries = []

    sync_collection(image_files, image_id, image_data)

    # Func4: visualització (mode 0 per no bloquejar l'execució)
    for uuid in image_data.uuids()[:3]:
        viewer.show_image(uuid, 0)
        print()

    # Func6: cerques
    queries = {
        "prompt 'portrait'": search.prompt("portrait"),
        "prompt 'art'":      search.prompt("art"),
        "model 'SD'":        search.model("SD"),
        "sampler 'k_'":      search.sampler("k_"),
        "date '2022'":       search.date("2022"),
    }
    for label, result in queries.items():
        print("Cerca {:<20}: {} resultats".format(label, len(result)))

    art_and_sd = search.and_operator(queries["prompt 'art'"], queries["model 'SD'"])
    portrait_or_art = search.or_operator(queries["prompt 'portrait'"], queries["prompt 'art'"])
    print("AND art/SD           : {} resultats".format(len(art_and_sd)))
    print("OR portrait/art      : {} resultats\n".format(len(portrait_or_art)))

    # Func7: galeries generades a partir de cerques
    galleries.append(gallery_from_search("Art amb SD", art_and_sd, image_id, image_data, viewer))
    galleries.append(gallery_from_search("Portraits o art", portrait_or_art, image_id, image_data, viewer))
    demo = galleries[-1]
    demo.remove_first_image()
    demo.remove_last_image()

    # Func5: galeria des d'un arxiu JSON
    json_gallery = Gallery(image_id, viewer)
    try:
        json_gallery.load_file(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                            "galleries", "sample_gallery.json"))
        galleries.append(json_gallery)
    except OSError:
        pass

    for gallery in galleries:
        print("Galeria '{}': {} imatges".format(gallery.name, len(gallery)))

    cfg.DISPLAY_MODE = 0
    print()
    json_gallery.show()


if __name__ == "__main__":
    main()
