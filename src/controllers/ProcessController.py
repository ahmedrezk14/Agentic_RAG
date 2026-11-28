from pydoc import Doc

from .BaseController import BaseController
from .ProjectController import ProjectController
import os
from langchain_community.document_loaders import TextLoader,PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from models import ProcessingEnum
from typing import List
from dataclasses import dataclass

@dataclass
class Document:
    page_content: str
    metadata: dict

class ProcessController(BaseController):

    def __init__(self,project_id:str):
        super().__init__()
        self.project_id=project_id
        self.project_path=ProjectController().get_project_path(project_id=project_id)

    def get_file_extention(self,file_id:str):
        return os.path.splitext(file_id)[-1]

    def get_file_loader(self,file_id:str):

        file_ext=self.get_file_extention(file_id=file_id)
        file_path=os.path.join(self.project_path,file_id)

        if not os.path.exists(file_path):
            return None

        if file_ext == ProcessingEnum.TXT.value:
            return TextLoader(file_path,encoding="utf-8")

        if file_ext == ProcessingEnum.PDF.value:
            return PyMuPDFLoader(file_path)

        return None

    def get_file_content(self,file_id:str):

        loader=self.get_file_loader(file_id=file_id)

        if loader:
            return loader.load()

        return None

    def process_file_content(self,file_content:list,file_id:str,
                             chunk_size:int=800,overlap_size: int=120):
        
        text_spllitter=RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=overlap_size,
            length_function=len, # lamda fun 
            separators=['\n\n','\n','. ',', ','، ', ' ', '']
        )

        file_content_texts=[]
        file_content_metadata=[]

        for rec in file_content:
            if not rec.page_content:
                continue

            meta_data=dict(rec.metadata) if rec.metadata else {}
            if file_id :
                meta_data['source']=file_id

            file_content_texts.append(rec.page_content)
            file_content_metadata.append(meta_data)
        
        chunks=text_spllitter.create_documents(
            texts=file_content_texts,
            metadatas=file_content_metadata
        )
        
        return [chunk for chunk in chunks if len(chunk.page_content.strip())>1]
    
    def process_simpler_splitter(self, texts:List[str], metadatas, chunk_size:int=200, splitter_tag="\n", file_id:str=None):
        full_text=" ".join(texts)
        # split by splitter_tag
        lines=[doc.strip() for doc in full_text.split(splitter_tag) if len(doc.strip())>1]
        chunks=[]
        current_chunk=""
        base_metadata={'source':file_id} if file_id else {}
        for line in lines:
            current_chunk+=line+splitter_tag
            if len(current_chunk)>=chunk_size:
                chunks.append(Document(
                        page_content=current_chunk.strip(),
                        metadata=dict(base_metadata)
                    ))
                current_chunk=""

        if len(current_chunk)>0:
            chunks.append(Document(
                    page_content=current_chunk.strip(),
                    metadata=dict(base_metadata)
                ))
            current_chunk=""  
              
        return chunks

