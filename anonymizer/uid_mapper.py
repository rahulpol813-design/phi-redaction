from pydicom.uid import generate_uid

class UidMapper:
    
    #UID remapping consistent across all slices of a study.
    _uid_cache: dict[str, str]

    def __init__(self):
        self._uid_cache = {}

    def get_or_create(self, original_uid: str) -> str:
        if not original_uid:
            return ""
        if original_uid not in self._uid_cache:
            self._uid_cache[original_uid] = str(generate_uid())
        return self._uid_cache[original_uid]


    
